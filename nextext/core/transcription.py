"""Audio transcription via an external OpenAI-compatible Whisper API.

An external ``/vad`` speech guard (see :func:`nextext.core.vad.has_speech`)
keeps silent and noise-only audio away from the remote endpoint; speaker
diarization is handled separately by the pipeline (see
:mod:`nextext.core.diarization`), not by this module.
"""

import threading
from datetime import timedelta
from pathlib import Path as Path  # re-exported for tests that monkeypatch nextext.core.transcription.Path
from typing import Any

import pandas as pd
from loguru import logger
from openai import APIStatusError, OpenAI

from nextext.core.audio import normalize_for_transcription, video_without_audio
from nextext.core.inference_trace import correlation_headers, record_inference, reply_usage
from nextext.core.outcomes import SkipReason
from nextext.core.vad import has_speech
from nextext.utils.env_cfg import WhisperClientConfig, load_inference_env, load_whisper_env
from nextext.utils.log_cfg import error_label
from nextext.utils.mappings_loader import load_mappings

OPENAI_WHISPER_MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024

# Segments with ``no_speech_prob`` above this threshold are discarded.
# Whisper's built-in filter requires *both* high ``no_speech_prob`` and low
# ``avg_logprob``, which lets confident hallucinations on silent audio slip
# through.  Filtering on ``no_speech_prob`` alone catches them.
NO_SPEECH_THRESHOLD: float = 0.6


class _WhisperCalls:
    """A thread-safe count of this process's Whisper requests in flight.

    Entered around each transcription or translation request, so the readiness
    probe (:mod:`nextext.api.readiness`) can tell a Whisper that is busy with a
    job's upload from one that is down. The count is the process's own: a
    second Nextext, or any other caller of the same endpoint, is not seen.
    """

    def __init__(self) -> None:
        """Start with nothing in flight."""
        self._lock = threading.Lock()
        self._count = 0

    def __enter__(self) -> None:
        """Count one more request in flight."""
        with self._lock:
            self._count += 1

    def __exit__(self, *_exc: object) -> None:
        """Count one fewer, whether the request answered or raised."""
        with self._lock:
            self._count -= 1

    @property
    def in_flight(self) -> int:
        """Return how many requests are in flight now.

        Returns:
            int: The count, ``0`` when Whisper is idle as far as this process knows.
        """
        with self._lock:
            return self._count


#: Wrap a Whisper request: ``with whisper_call: client.audio...create(...)``.
whisper_call = _WhisperCalls()


def whisper_calls_in_flight() -> int:
    """Return how many Whisper requests this process has in flight.

    Returns:
        int: The count from :data:`whisper_call`.
    """
    return whisper_call.in_flight


def build_whisper_client(cfg: WhisperClientConfig, **options: Any) -> OpenAI:
    """Build the OpenAI-compatible client for the Whisper endpoint.

    The one place the endpoint's base URL and key become a client, so the
    transcriber and the readiness probe (:mod:`nextext.api.readiness`) always
    reach the same endpoint the same way.

    Args:
        cfg (WhisperClientConfig): The endpoint, key and model from
            :func:`nextext.utils.env_cfg.load_whisper_env`. An empty base URL
            leaves the SDK's built-in default.
        **options: Further ``OpenAI`` constructor options (``timeout``,
            ``max_retries``).

    Returns:
        OpenAI: A new client; the caller owns it.
    """
    client_kwargs: dict[str, Any] = {"api_key": cfg.api_key, **options}
    base_url = cfg.api_base.rstrip("/")
    if base_url:
        client_kwargs["base_url"] = base_url
    return OpenAI(**client_kwargs)


def _normalize_whisper_language(value: str | None) -> str | None:
    """Coerce a Whisper API ``language`` field to an ISO 639-1 code.

    OpenAI's ``/v1/audio/transcriptions`` endpoint returns the lowercased full
    language name (e.g. ``"german"``), while the local ``openai-whisper``
    package returns the ISO code (e.g. ``"de"``). Downstream consumers
    (spaCy model selection, language pickers) expect the ISO form, so
    normalize here using ``whisper_languages.json`` as the source of truth.

    Args:
        value (str | None): The raw ``language`` field from the Whisper
            response, either an ISO code or a full English language name.

    Returns:
        str | None: The ISO 639-1/2 code if ``value`` matches a known Whisper
        language name; the original ``value`` if it was already an ISO code,
        empty, ``None``, or unrecognized.
    """
    if not value:
        return value
    if len(value) <= 3 and value.islower():
        return value
    code_to_name = load_mappings("whisper_languages.json")
    name_to_code = {name.lower(): code for code, name in code_to_name.items()}
    return name_to_code.get(value.lower(), value)


def _filter_no_speech_segments(
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop segments whose ``no_speech_prob`` exceeds the threshold.

    Whisper's built-in filter is conservative (it also requires a low
    ``avg_logprob``) and lets confident hallucinations on quiet or
    silent audio through. Filtering on ``no_speech_prob`` alone catches
    those; the same threshold is applied to the local and external paths
    so downstream output is consistent regardless of provider.

    Args:
        segments (list[dict[str, Any]]): Raw Whisper segment dicts; missing
            ``no_speech_prob`` is treated as ``0.0``.

    Returns:
        list[dict[str, Any]]: The filtered segment list. When nothing is
            dropped the original list object is returned unchanged (identity
            preserved).
    """
    filtered = [seg for seg in segments if float(seg.get("no_speech_prob", 0.0)) <= NO_SPEECH_THRESHOLD]
    dropped = len(segments) - len(filtered)
    if dropped:
        logger.info(
            "Dropped {}/{} segments with no_speech_prob > {}.",
            dropped,
            len(segments),
            NO_SPEECH_THRESHOLD,
        )
        return filtered
    return segments


def _seconds_to_time(seconds: float) -> str:
    """Convert seconds to a string representation of time in the format HH:MM:SS.

    Args:
        seconds (float): The number of seconds to convert.

    Returns:
        str: The string representation of time in the format HH:MM:SS.
    """
    return str(timedelta(seconds=round(seconds)))


def _ends_with_punctuation(text: str) -> bool:
    """Check if the given text ends with a sentence-ending punctuation mark.

    Args:
        text (str): The text string to check.

    Returns:
        bool: True if the text ends with a supported sentence-ending punctuation mark, otherwise False.
    """
    return text.strip().endswith((".", "!", "?", "؟", "۔"))  # noqa: RUF001 - Arabic full stop


def _merge_transcriptions_by_sentence(
    data: pd.DataFrame,
    start_column: str = "start",
    end_column: str = "end",
    speaker_column: str = "speaker",
    text_column: str = "text",
) -> pd.DataFrame:
    """Merge transcriptions by sentences based on punctuation.

    Args:
        data (pd.DataFrame): The original DataFrame containing transcription data.
        start_column (str): Column name for segment start times.
        end_column (str): Column name for segment end times.
        speaker_column (str): Column name for speaker labels.
        text_column (str): Column name for transcribed text.

    Returns:
        pd.DataFrame: A new DataFrame with merged sentences and adjusted timestamps.
    """
    output_columns: list[str] = [start_column, end_column]
    has_speaker = speaker_column in data.columns
    if has_speaker:
        output_columns.append(speaker_column)
    output_columns.append(text_column)

    if data.empty or text_column not in data.columns:
        logger.warning("No transcription rows were available for sentence merging.")
        return pd.DataFrame(columns=pd.Index(output_columns))

    def _build_empty_row() -> dict[str, Any]:
        row: dict[str, Any] = {
            start_column: None,
            end_column: None,
            text_column: "",
        }
        if has_speaker:
            row[speaker_column] = None
        return row

    def _append_current_row(end_value: Any) -> None:
        current_text = str(current_row[text_column] or "").strip()
        if not current_text:
            return
        current_row[end_column] = end_value
        current_row[text_column] = current_text
        new_rows.append(current_row.copy())

    new_rows: list[dict[str, Any]] = []
    current_row = _build_empty_row()
    previous_end: Any = None

    for _, row in data.iterrows():
        row_speaker = row.get(speaker_column) if has_speaker else None
        current_text = str(current_row[text_column] or "").strip()
        if has_speaker and current_text and current_row.get(speaker_column) != row_speaker:
            _append_current_row(previous_end)
            current_row = _build_empty_row()

        if current_row.get(start_column) is None:
            current_row[start_column] = row.get(start_column)
        if has_speaker and current_row.get(speaker_column) is None:
            current_row[speaker_column] = row_speaker

        if row[text_column]:
            current_row[text_column] += row[text_column].strip() + " "

        previous_end = row.get(end_column)
        if _ends_with_punctuation(row[text_column]):
            _append_current_row(previous_end)
            current_row = _build_empty_row()

    if str(current_row[text_column] or "").strip():
        _append_current_row(previous_end)

    merged_df = pd.DataFrame(new_rows, columns=pd.Index(output_columns))
    logger.info("Transcriptions successfully merged by sentence.")
    return merged_df


class ExternalWhisperTranscriber:
    """Transcribe audio via an external OpenAI-compatible Whisper API.

    Speaker diarization is not performed by this class — the pipeline
    diarizes separately (see :mod:`nextext.core.diarization`) and merges
    speaker labels into the transcribed segments itself.

    Attributes:
        file_path (Path): Path to the audio file.
        src_lang (str | None): Source language code; populated from API response if not provided.
        task (str): Task type, "transcribe" or "translate".

    Methods:
        transcription(): Call the external API and store segment + word results.
        transcript_output(): Return the transcription result as a DataFrame.
    """

    def __init__(
        self,
        file_path: Path,
        trg_lang: str | None = None,
        src_lang: str | None = None,
        model_id: str = "whisper-1",
        task: str = "transcribe",
        start_column: str = "start",
        end_column: str = "end",
        speaker_column: str = "speaker",
        text_column: str = "text",
        scratch_dir: Path | None = None,
    ) -> None:
        """Initialize the ExternalWhisperTranscriber.

        Args:
            file_path (Path): Path to the audio file.
            trg_lang (str | None): Accepted for interface compatibility; not forwarded to the API.
            src_lang (str | None): Source language code. Defaults to None (API auto-detects).
            model_id (str): Model name to pass to the external API. Defaults to "whisper-1".
            task (str): "transcribe" or "translate". Defaults to "transcribe".
            start_column (str): DataFrame column for segment start times.
            end_column (str): DataFrame column for segment end times.
            speaker_column (str): DataFrame column for speaker labels.
            text_column (str): DataFrame column for transcribed text.
            scratch_dir (Path | None): Directory for the temporary FLAC
                re-encode; ``None`` uses the system temp directory. The API
                passes the job's own directory, so the copy goes wherever the
                upload goes.
        """
        self.file_path = file_path
        self.scratch_dir = scratch_dir
        self.src_lang = src_lang
        self.task = task
        self._model_id = model_id
        self.start_column = start_column
        self.end_column = end_column
        self.speaker_column = speaker_column
        self.text_column = text_column
        self.transcription_result: dict[str, Any] | None = None
        # Set by ``transcription()`` when a run yields no usable segments, so
        # callers can tell the three no-transcript causes apart.
        self.skip_reason: SkipReason | None = None
        self._client: Any = None

    @property
    def _get_client(self) -> Any:
        """Lazily create the OpenAI-compatible client from the Whisper endpoint config.

        The endpoint resolves via
        :func:`nextext.utils.env_cfg.load_whisper_env`: the dedicated
        ``WHISPER_API_BASE``/``WHISPER_API_KEY`` pair when set, else the
        central ``OPENAI_API_BASE``/``OPENAI_API_KEY``.

        Returns:
            Any: The cached OpenAI client instance.
        """
        if self._client is None:
            self._client = build_whisper_client(load_whisper_env())
        return self._client

    def transcription(self) -> None:
        """Call the external Whisper API and store the segment results.

        Two hallucination guards bracket the request:

        1. **External /vad guard** (see :func:`nextext.core.vad.has_speech`)
           — the file is screened by the ``/vad`` service before any
           Whisper request, so silent / noise-only files never reach the
           paid endpoint. The guard is fail-open: an unset or unreachable
           service lets the file through.
        2. **no_speech_prob post-filter** — segments whose
           ``no_speech_prob`` exceeds :data:`NO_SPEECH_THRESHOLD` are
           dropped from the returned payload.

        A video with no audio track at all is skipped before either guard
        (``skip_reason`` ``no_audio_stream``): there is nothing to screen or
        transcribe, and the keyframe stage still runs over its pictures.

        Before the request the upload is re-encoded to 16 kHz mono FLAC
        (see :func:`nextext.core.audio.normalize_for_transcription`) so
        libsndfile-only Whisper servers can decode any source format; an
        undecodable file raises
        :class:`~nextext.core.audio.AudioDecodeError`.

        Whisper's built-in ``translate`` task always targets English and
        is exposed by OpenAI-compatible servers as a separate
        ``/v1/audio/translations`` endpoint. ``task`` itself is not
        accepted on either endpoint.

        The request is reported to the open inference trace (task ``asr``)
        for the audit log and carries the work's ``X-Request-ID`` when one is
        set (:mod:`nextext.core.inference_trace`).
        """
        self.skip_reason = None
        if video_without_audio(self.file_path):
            logger.info("The upload is a video with no audio track; skipping transcription and the /vad request.")
            self.transcription_result = {"segments": [], "words": []}
            self.skip_reason = "no_audio_stream"
            return
        if not has_speech(self.file_path):
            logger.warning(
                "VAD service reported no speech in {}; skipping external transcription request.",
                self.file_path.name,
            )
            self.transcription_result = {"segments": [], "words": []}
            self.skip_reason = "vad_no_speech"
            return

        provider = load_inference_env().provider
        with normalize_for_transcription(self.file_path, scratch_dir=self.scratch_dir) as audio_path:
            file_size = audio_path.stat().st_size
            logger.info(
                "External Whisper request: model='{}' task='{}' language='{}' "
                "file='{}' (normalized from '{}') size={}B",
                self._model_id,
                self.task,
                self.src_lang,
                audio_path.name,
                self.file_path.name,
                file_size,
            )
            if provider == "openai" and file_size > OPENAI_WHISPER_MAX_UPLOAD_BYTES:
                size_mb = file_size / (1024 * 1024)
                limit_mb = OPENAI_WHISPER_MAX_UPLOAD_BYTES / (1024 * 1024)
                raise ValueError(
                    f"Audio file '{self.file_path.name}' is {size_mb:.1f} MB after "
                    f"normalization, which exceeds OpenAI's {limit_mb:.0f} MB Whisper "
                    "upload limit. Compress or split the file before retrying, or point "
                    "WHISPER_API_BASE at a self-hosted endpoint without a hard cap "
                    "(e.g. the vllm-service audio container)."
                )
            client = self._get_client
            headers = correlation_headers()
            with open(audio_path, "rb") as f:
                try:
                    if self.task == "translate":
                        translate_kwargs: dict[str, Any] = {
                            "model": self._model_id,
                            "file": f,
                            "response_format": "verbose_json",
                        }
                        if headers:
                            translate_kwargs["extra_headers"] = headers
                        with whisper_call:
                            response = client.audio.translations.create(**translate_kwargs)
                    else:
                        kwargs: dict[str, Any] = {
                            "model": self._model_id,
                            "file": f,
                            "response_format": "verbose_json",
                            "timestamp_granularities": ["segment", "word"],
                        }
                        if self.src_lang:
                            kwargs["language"] = self.src_lang
                        if headers:
                            kwargs["extra_headers"] = headers
                        with whisper_call:
                            response = client.audio.transcriptions.create(**kwargs)
                except APIStatusError as exc:
                    record_inference("asr", self._model_id, ok=False)
                    logger.error("External Whisper API error: {}", error_label(exc))
                    raise
                except Exception:
                    record_inference("asr", self._model_id, ok=False)
                    raise
        input_tokens, output_tokens = reply_usage(response)
        record_inference("asr", self._model_id, ok=True, input_tokens=input_tokens, output_tokens=output_tokens)
        raw_segments = [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "no_speech_prob": float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
            }
            for seg in response.segments
        ]
        segments = _filter_no_speech_segments(raw_segments)
        if not segments:
            # Distinguish "the endpoint returned nothing" from "everything it
            # returned scored as non-speech" — different operator stories.
            self.skip_reason = "asr_all_segments_filtered" if raw_segments else "asr_empty_transcript"
        words = [
            {
                "word": str(getattr(w, "word", "")),
                "start": float(getattr(w, "start", 0.0)),
                "end": float(getattr(w, "end", 0.0)),
            }
            for w in (getattr(response, "words", None) or [])
        ]
        self.transcription_result = {"segments": segments, "words": words}
        # Treat both None and "" as "no language pinned": the API layer passes an
        # empty string for auto-detect, so capture the language Whisper detected.
        if not self.src_lang:
            self.src_lang = _normalize_whisper_language(getattr(response, "language", None))
        logger.info(
            "External transcription complete: {} segments, language={}",
            len(segments),
            self.src_lang,
        )

    def transcript_output(self) -> pd.DataFrame:
        """Get the external transcription result as a DataFrame.

        A ``speaker`` column is included only when the segments carry two or
        more distinct speaker labels; a single detected speaker (or none)
        yields a clean, speaker-free transcript.

        Returns:
            pd.DataFrame: A DataFrame containing the transcription results,
            including a speaker column when ≥2 distinct speakers were labeled.

        Raises:
            ValueError: If transcription has not been run yet.
        """
        if self.transcription_result is None or "segments" not in self.transcription_result:
            raise ValueError("Transcription result is not available. Run transcription first.")

        segments = self.transcription_result["segments"]
        speakers_present = {str(item["speaker"]) for item in segments if item.get("speaker")}
        has_speaker = len(speakers_present) >= 2

        rows = []
        for item in segments:
            row = [
                _seconds_to_time(item["start"]),
                _seconds_to_time(item["end"]),
            ]
            if has_speaker:
                row.append(item.get("speaker", "Unknown"))
            row.append(item["text"])
            rows.append(row)

        columns: list[str] = [self.start_column, self.end_column]
        if has_speaker:
            columns.append(self.speaker_column)
        columns.append(self.text_column)

        df = pd.DataFrame(rows, columns=pd.Index(columns))
        if self.transcription_result.get("sentences_restored"):
            # One row per sentence already; a row without a closing mark would
            # be merged with everything up to the next one.
            return df[df[self.text_column].str.strip() != ""].reset_index(drop=True)
        return _merge_transcriptions_by_sentence(
            df,
            self.start_column,
            self.end_column,
            self.speaker_column,
            self.text_column,
        )
