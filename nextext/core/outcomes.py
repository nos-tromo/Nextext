"""Typed outcome vocabulary shared by the pipeline, the API, and the CLI.

A run can end without a transcript for four distinct reasons, and a job can
fail for reasons the user can act on (an undecodable upload) or cannot (an
inference outage, a bug). Both used to collapse into one string — a single hardcoded
``"No speech detected in audio file."`` and a generic ``"Job failed."`` — so
neither the user nor the logs could tell the cases apart.

The codes here are the machine-readable contract: the backend puts a code on
the job snapshot, SSE events, and its log lines and metrics; the frontend
localizes it. The human-readable English strings below are a fallback for
non-UI consumers (CLI logs, older clients) — the SPA renders its own
translations keyed off the code and never displays this prose.
"""

from dataclasses import dataclass
from typing import Literal, get_args

#: Why a completed job produced no transcript.
SkipReason = Literal[
    "vad_no_speech",
    "asr_empty_transcript",
    "asr_all_segments_filtered",
    "no_audio_stream",
]

#: Why a job failed. ``undecodable_media`` is the upload's to fix and
#: ``inference_unavailable`` an outage of the inference services (a connection
#: failure, HTTP 429 or 5xx), which a later try may not meet; ``internal`` is
#: everything else the user cannot act on (a bug, a rejected request). Detail
#: stays in the logs, never in a response.
FailureCode = Literal[
    "undecodable_media",
    "inference_unavailable",
    "internal",
]

SKIP_REASONS: tuple[str, ...] = get_args(SkipReason)
FAILURE_CODES: tuple[str, ...] = get_args(FailureCode)


@dataclass
class Coverage:
    """How much of its input an analysis judged.

    An analysis that keeps going after a failed request ends with fewer units
    judged than it was given. The PDF report needs the difference: without it a
    partly failed check would read as one that found nothing.

    Attributes:
        total (int): Units the analysis was given (segments, frames, requests).
        judged (int): Units it reached a verdict on.
    """

    total: int = 0
    judged: int = 0


_SKIP_REASON_TEXT: dict[str, str] = {
    "vad_no_speech": "No speech detected in the audio.",
    "asr_empty_transcript": "Transcription returned no text for this file.",
    "asr_all_segments_filtered": "Only non-speech audio was detected; all transcribed segments were discarded.",
    "no_audio_stream": "The file has no audio track.",
}


def skip_reason_text(code: SkipReason | None) -> str:
    """Return the English fallback prose for a skip reason code.

    Args:
        code (SkipReason | None): The typed reason, or ``None`` when the
            cause is unknown (e.g. an empty transcript from a path that
            records no code).

    Returns:
        str: A human-readable sentence. Unknown or missing codes fall back
        to the generic "no processable speech" wording.
    """
    if code is None:
        return "No processable speech was found in the file."
    return _SKIP_REASON_TEXT.get(code, "No processable speech was found in the file.")
