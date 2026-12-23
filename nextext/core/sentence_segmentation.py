"""Sentence-restoration agent: recover sentence boundaries for low-punctuation transcripts.

Whisper transcribes some scripts (notably Arabic) with essentially no terminal
punctuation, so ``_merge_transcriptions_by_sentence`` cannot find sentence
boundaries and rows grow to whole speaker turns. This agent asks ``TEXT_MODEL``
(via :class:`nextext.core.openai_cfg.InferencePipeline`) to write the contiguous
word stream with one sentence per line, takes nothing from the reply but where
the sentences end and with which mark, and rebuilds the segment list so each
segment is one sentence. Words and times stay Whisper's. It is fail-soft: where
the model is unreachable or its reply unusable, Whisper's own segments stay.
"""

from bisect import bisect_left
from difflib import SequenceMatcher
from typing import Any

from loguru import logger

from nextext.core.diarization import _speaker_by_overlap
from nextext.core.openai_cfg import InferencePipeline
from nextext.core.transcription import _ends_with_punctuation
from nextext.utils.log_cfg import error_label

_TERMINAL_MARKS: tuple[str, ...] = (".", "!", "?", "؟", "۔", "…")  # noqa: RUF001 - Arabic marks


def terminal_punctuation_ratio(text: str) -> float:
    """Report the terminal-punctuation density of a transcript.

    Density is the count of sentence-terminal marks (the ASCII ``. ! ?`` plus
    their Arabic and ellipsis equivalents, as listed in ``_TERMINAL_MARKS``)
    divided by the whitespace-delimited word count — a language-agnostic proxy
    for whether the text carries sentence boundaries. Used to gate restoration.

    Args:
        text (str): The transcript text to measure.

    Returns:
        float: Marks-per-word ratio; ``0.0`` for empty or whitespace-only text.
    """
    words = text.split()
    if not words:
        return 0.0
    marks = sum(text.count(mark) for mark in _TERMINAL_MARKS)
    return marks / len(words)


_QUESTION_MARKS: str = "?؟？"  # noqa: RUF001 - Arabic and fullwidth marks
_EXCLAMATION_MARKS: str = "!！"  # noqa: RUF001 - fullwidth mark
_SEGMENT_WORD_BUDGET: int = 150
# Leaves room for a reasoning model's thinking, which counts against the cap.
_SEGMENT_MAX_TOKENS: int = 4096
_MIN_COPIED: float = 0.8
_MIN_WORDS_PER_SENTENCE: int = 3
_MAX_FAILURES_IN_A_ROW: int = 3


def _parse_sentences(reply: str, words: list[str]) -> list[tuple[int, str]] | None:
    """Find where the reply's lines end in the words the model was given.

    Letters and digits are compared, not words, so a changed word, other
    capitals or a script written without spaces do not lose the alignment.

    Args:
        reply (str): The model reply, one sentence per line.
        words (list[str]): The words of the window, in order.

    Returns:
        list[tuple[int, str]] | None: Ascending ``(inclusive_end_index, mark)``
            pairs, the last one at the last word; ``None`` when the reply is not
            a copy of the words or makes nearly every word a sentence.
    """
    source: list[str] = []
    owners: list[int] = []
    for index, word in enumerate(words):
        for char in word.casefold():
            if char.isalnum():
                source.append(char)
                owners.append(index)

    copied: list[str] = []
    line_ends: list[tuple[int, str]] = []
    for line in reply.splitlines():
        letters = [char for char in line.casefold() if char.isalnum()]
        if not letters:
            continue
        copied.extend(letters)
        closing = ""
        for char in reversed(line):
            if char.isalnum():
                break
            closing += char
        mark = "."
        if any(char in _QUESTION_MARKS for char in closing):
            mark = "?"
        elif any(char in _EXCLAMATION_MARKS for char in closing):
            mark = "!"
        line_ends.append((len(copied) - 1, mark))

    matched: dict[int, int] = {}
    for block in SequenceMatcher(None, source, copied, autojunk=False).get_matching_blocks():
        for offset in range(block.size):
            matched[block.b + offset] = block.a + offset
    if not source or len(matched) < _MIN_COPIED * len(source):
        return None

    marks_by_index: dict[int, str] = {}
    for position, mark in line_ends[:-1]:
        following = matched.get(position + 1)
        if following is not None and (following == 0 or owners[following - 1] != owners[following]):
            # The next line starts a word: everything before it, words the
            # model left out included, belongs to this line.
            end = owners[following] - 1
        elif position in matched:
            end = owners[matched[position]]
        else:
            continue
        if end >= 0:
            marks_by_index.setdefault(end, mark)
    marks_by_index[len(words) - 1] = line_ends[-1][1]
    if len(marks_by_index) > 3 and len(marks_by_index) * _MIN_WORDS_PER_SENTENCE > len(words):
        return None
    return sorted(marks_by_index.items())


def _whisper_boundaries(words: list[dict[str, Any]], segment_ends: list[float]) -> list[tuple[int, str]]:
    """Return the ends of Whisper's own segments, without a closing mark.

    Args:
        words (list[dict[str, Any]]): Words with ``start``/``end`` (non-empty).
        segment_ends (list[float]): Ascending end times of Whisper's segments.

    Returns:
        list[tuple[int, str]]: Ascending ``(inclusive_end_index, "")`` pairs,
            the last one at the last word.
    """
    owners = [bisect_left(segment_ends, (float(word["start"]) + float(word["end"])) / 2) for word in words]
    ends = [index for index in range(len(words) - 1) if owners[index] != owners[index + 1]]
    return [(index, "") for index in [*ends, len(words) - 1]]


class _SentenceModel:
    """``TEXT_MODEL`` as asked for sentences, until it proves unsuitable for one transcript."""

    def __init__(self, inference_pipeline: InferencePipeline) -> None:
        """Start with a model that has not failed yet.

        Args:
            inference_pipeline (InferencePipeline): Shared inference client.
        """
        self._pipeline = inference_pipeline
        self._failures = 0

    @property
    def usable(self) -> bool:
        """Whether the model is still worth asking.

        Returns:
            bool: ``False`` after :data:`_MAX_FAILURES_IN_A_ROW` unusable replies.
        """
        return self._failures < _MAX_FAILURES_IN_A_ROW

    def boundaries(self, window: list[dict[str, Any]]) -> list[tuple[int, str]] | None:
        """Ask for the sentences of one window.

        Args:
            window (list[dict[str, Any]]): Words with a ``word`` key (non-empty).

        Returns:
            list[tuple[int, str]] | None: Ascending ``(inclusive_end_index,
                mark)`` pairs, or ``None`` when no usable reply came.
        """
        words = [str(word["word"]).strip() for word in window]
        if not any(char.isalnum() for word in words for char in word):
            return [(len(words) - 1, "")]
        found: list[tuple[int, str]] | None = None
        try:
            reply = self._pipeline.call_model_reply(
                prompt=self._pipeline.load_prompt("sentence_segment").format(text=" ".join(words)),
                include_system_prompt=False,
                temperature=0.0,
                num_predict=_SEGMENT_MAX_TOKENS,
            )
            if reply.finish_reason == "length":
                problem = "the reply was cut off"
            else:
                found = _parse_sentences(reply.content, words)
                problem = "the reply does not split the text into sentences"
        except Exception as exc:  # fail-soft: Whisper's segments stay
            problem = error_label(exc)
        if found is not None:
            self._failures = 0
            return found
        self._failures += 1
        logger.warning("Sentence restoration failed for {} words; keeping Whisper's segments: {}", len(words), problem)
        if not self.usable:
            logger.warning("Sentence restoration failed {} times in a row; no further requests.", self._failures)
        return None


def _segment_run(
    run_words: list[dict[str, Any]],
    segment_ends: list[float],
    model: _SentenceModel,
) -> list[tuple[int, str]]:
    """Find the sentence boundaries of one contiguous run of words.

    The run is sent in windows of :data:`_SEGMENT_WORD_BUDGET` words. A window's
    last sentence may go on after it, so it is asked about again at the start of
    the next one, unless it fills more than half the window.

    Args:
        run_words (list[dict[str, Any]]): Words with ``word``/``start``/``end``.
        segment_ends (list[float]): Ascending end times of Whisper's segments.
        model (_SentenceModel): The model asked for sentences.

    Returns:
        list[tuple[int, str]]: Ascending ``(inclusive_end_index, mark)`` pairs
            spanning the run; the last index is ``len(run_words) - 1``.
    """
    boundaries: list[tuple[int, str]] = []
    total = len(run_words)
    start = 0
    while start < total:
        window = run_words[start : start + _SEGMENT_WORD_BUDGET] if model.usable else run_words[start:]
        local = model.boundaries(window) if model.usable else None
        if local is None:
            local = _whisper_boundaries(window, segment_ends)
        if start + len(window) < total and len(local) > 1:
            unfinished = len(window) - 1 - local[-2][0]
            if unfinished <= len(window) // 2:
                local = local[:-1]
        boundaries.extend((start + index, mark) for index, mark in local)
        start += local[-1][0] + 1
    return boundaries


def _speaker_runs(
    words: list[dict[str, Any]],
    turns: list[dict[str, Any]] | None,
) -> list[tuple[str | None, list[dict[str, Any]]]]:
    """Partition words into contiguous same-speaker runs.

    Mirrors :func:`nextext.core.diarization.build_speaker_segments`: a word
    overlapping no turn does not force a split (it joins the surrounding run);
    only a change between two labelled speakers starts a new run. With no turns,
    the whole word list is one unlabelled run.

    Args:
        words (list[dict[str, Any]]): Words with ``start``/``end`` keys.
        turns (list[dict[str, Any]] | None): Canonicalized speaker turns, or None.

    Returns:
        list[tuple[str | None, list[dict[str, Any]]]]: ``(speaker, words)`` runs
            in order.
    """
    if not turns:
        return [(None, list(words))]
    runs: list[tuple[str | None, list[dict[str, Any]]]] = []
    run_words: list[dict[str, Any]] = []
    run_speaker: str | None = None
    for word in words:
        speaker = _speaker_by_overlap(float(word["start"]), float(word["end"]), turns)
        if run_words and speaker is not None and run_speaker is not None and speaker != run_speaker:
            runs.append((run_speaker, run_words))
            run_words = []
            run_speaker = None
        run_words.append(word)
        if speaker is not None:
            run_speaker = speaker
    if run_words:
        runs.append((run_speaker, run_words))
    return runs


def _build_sentence(
    sentence_words: list[dict[str, Any]],
    speaker: str | None,
    mark: str,
) -> dict[str, Any]:
    """Build one sentence segment from a run of words.

    Args:
        sentence_words (list[dict[str, Any]]): Consecutive words with
            ``word``/``start``/``end`` keys (non-empty).
        speaker (str | None): The sentence's speaker label, if any.
        mark (str): Terminal mark to append when the text lacks one; ``""`` for
            none. A question mark follows the script of the text.

    Returns:
        dict[str, Any]: A segment with ``start``/``end``/``text`` and an optional
            ``speaker`` key.
    """
    text = " ".join(str(word["word"]).strip() for word in sentence_words).strip()
    if mark == "?" and any("\u0600" <= char <= "\u06ff" and char.isalpha() for char in text):
        mark = "؟"
    if text and mark and not _ends_with_punctuation(text):
        text = f"{text}{mark}"
    segment: dict[str, Any] = {
        "start": float(sentence_words[0]["start"]),
        "end": float(sentence_words[-1]["end"]),
        "text": text,
    }
    if speaker is not None:
        segment["speaker"] = speaker
    return segment


def restore_sentence_segments(
    words: list[dict[str, Any]],
    turns: list[dict[str, Any]] | None,
    segments: list[dict[str, Any]],
    inference_pipeline: InferencePipeline,
) -> list[dict[str, Any]]:
    """Re-segment a transcript into one segment per sentence.

    Each contiguous speaker run (the whole transcript when ``turns`` is None) is
    classified into sentences by :func:`_segment_run`, and one segment is emitted
    per sentence: ``start``/``end`` from the sentence's first/last word, text
    joined from the words with a restored terminal mark, and the run's speaker.
    Fail-soft: with no words it returns ``[]`` (the caller keeps its segments),
    and where the model gives no usable reply the rows follow Whisper's segments,
    without a restored mark.

    Args:
        words (list[dict[str, Any]]): Whisper words with ``word``/``start``/``end``.
        turns (list[dict[str, Any]] | None): Canonicalized speaker turns, or None
            when undiarized.
        segments (list[dict[str, Any]]): Whisper's segments with an ``end`` key.
        inference_pipeline (InferencePipeline): Shared inference client.

    Returns:
        list[dict[str, Any]]: Sentence-level segments with ``start``/``end``/
            ``text`` and an optional ``speaker`` key; ``[]`` when ``words`` empty.
    """
    if not words:
        return []
    model = _SentenceModel(inference_pipeline)
    segment_ends = sorted(float(segment["end"]) for segment in segments)
    result: list[dict[str, Any]] = []
    for speaker, run_words in _speaker_runs(words, turns):
        if not run_words:
            continue
        previous = 0
        for end_index, mark in _segment_run(run_words, segment_ends, model):
            sentence_words = run_words[previous : end_index + 1]
            if sentence_words:
                result.append(_build_sentence(sentence_words, speaker, mark))
            previous = end_index + 1
    return result
