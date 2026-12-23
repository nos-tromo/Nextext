"""Tests for the sentence-restoration agent."""

from typing import Any, override

import pytest

from nextext.core import sentence_segmentation
from nextext.core.openai_cfg import ChatReply, InferencePipeline
from nextext.core.sentence_segmentation import restore_sentence_segments, terminal_punctuation_ratio


def test_terminal_punctuation_ratio_high_for_punctuated_english() -> None:
    """Well-punctuated prose scores well above the 0.01 gate."""
    assert terminal_punctuation_ratio("Hello there. How are you? Fine!") > 0.05


def test_terminal_punctuation_ratio_zero_for_unpunctuated_arabic() -> None:
    """Unpunctuated Arabic scores 0.0."""
    text = "وصل وزير الخارجية إلى تل أبيب لإجراء محادثات مع المسؤولين"
    assert terminal_punctuation_ratio(text) == 0.0


def test_terminal_punctuation_ratio_empty_is_zero() -> None:
    """Whitespace-only text yields 0.0, not a division error."""
    assert terminal_punctuation_ratio("   ") == 0.0


class _FakePipeline(InferencePipeline):
    """InferencePipeline double returning queued replies, one per request."""

    def __init__(self, replies: list[str | ChatReply | Exception]) -> None:
        """Store the queued replies.

        Args:
            replies (list[str | ChatReply | Exception]): One entry per request;
                an exception is raised, an empty queue returns ``""``.
        """
        self.replies = list(replies)
        self.prompts: list[str] = []

    @override
    def load_prompt(self, keyword: str = "system") -> str:
        """Return a passthrough ``{text}`` template.

        Args:
            keyword (str): Prompt keyword; expected to be ``"sentence_segment"``.

        Returns:
            str: A template whose only placeholder is ``{text}``.
        """
        assert keyword == "sentence_segment"
        return "{text}"

    @override
    def call_model_reply(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = 0.1,
        seed: int = 42,
        stop: list[str] | None = None,
        num_predict: int | None = None,
        top_p: float | None = None,
        system_prompt: str | None = None,
        include_system_prompt: bool = True,
        think: bool | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatReply:
        """Record the prompt and answer with the next queued reply.

        Args:
            prompt (str): The rendered prompt.
            model (str | None): Unused test-double argument.
            temperature (float): Unused test-double argument.
            seed (int): Unused test-double argument.
            stop (list[str] | None): Unused test-double argument.
            num_predict (int | None): Unused test-double argument.
            top_p (float | None): Unused test-double argument.
            system_prompt (str | None): Unused test-double argument.
            include_system_prompt (bool): Unused test-double argument.
            think (bool | None): Unused test-double argument.
            response_format (dict[str, Any] | None): Unused test-double argument.

        Returns:
            ChatReply: The next queued reply, or an empty one when exhausted.

        Raises:
            Exception: The queued exception, when the next entry is one.
        """
        del model, temperature, seed, stop, num_predict
        del top_p, system_prompt, include_system_prompt, think, response_format
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if self.replies else ""
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, ChatReply) else ChatReply(reply, "stop")


def _words(text: str) -> list[dict[str, Any]]:
    """Build word dicts from a text, one word per second.

    Args:
        text (str): Whitespace-separated words.

    Returns:
        list[dict[str, Any]]: Word dicts with ``word``/``start``/``end``.
    """
    return [{"word": word, "start": float(i), "end": float(i) + 0.5} for i, word in enumerate(text.split())]


def _texts(segments: list[dict[str, Any]]) -> list[str]:
    """Return the segments' texts.

    Args:
        segments (list[dict[str, Any]]): Restored segments.

    Returns:
        list[str]: One text per segment.
    """
    return [segment["text"] for segment in segments]


_TALK = "the library opened today is it open on saturday what a lovely place"
_TALK_SEGMENTS = [{"start": 0.0, "end": 4.9, "text": "x"}, {"start": 4.9, "end": 13.0, "text": "y"}]
_TALK_BY_WHISPER = ["the library opened today is", "it open on saturday what a lovely place"]


def test_restore_takes_one_sentence_per_line() -> None:
    """Each reply line is a sentence, timed by Whisper's words and closed by the line's mark."""
    fake = _FakePipeline(["the library opened today.\nis it open on saturday?\nwhat a lovely place!"])

    segments = restore_sentence_segments(_words(_TALK), None, _TALK_SEGMENTS, fake)

    assert _texts(segments) == ["the library opened today.", "is it open on saturday?", "what a lovely place!"]
    assert [(seg["start"], seg["end"]) for seg in segments] == [(0.0, 3.5), (4.0, 8.5), (9.0, 12.5)]
    assert "speaker" not in segments[0]
    assert fake.prompts == [_TALK]


@pytest.mark.parametrize(
    "reply",
    [
        "the library opened now.\nis it open on saturday?\nwhat a lovely place!",
        "the library opened.\nis it open on saturday?\nwhat a lovely place!",
        "the library opened today again.\nis it open on saturday?\nwhat a lovely place!",
        "Sentences:\n\nThe library opened today.\nIs it open on Saturday?\nWhat a lovely place!",
    ],
    ids=["changed word", "missing word", "added word", "preamble and capitals"],
)
def test_restore_keeps_whispers_words(reply: str) -> None:
    """A model that alters words moves neither the text nor the sentence ends.

    Args:
        reply (str): The model's reply.
    """
    segments = restore_sentence_segments(_words(_TALK), None, _TALK_SEGMENTS, _FakePipeline([reply]))

    assert _texts(segments) == ["the library opened today.", "is it open on saturday?", "what a lovely place!"]


def test_restore_aligns_a_script_written_without_spaces() -> None:
    """Chinese comes back without the spaces between Whisper's words."""
    words = _words("图书馆 今天 开门 了 周六 也 开门 吗")
    reply = "图书馆今天开门了。\n周六也开门吗？"  # noqa: RUF001 - Chinese question mark

    segments = restore_sentence_segments(words, None, [], _FakePipeline([reply]))

    assert _texts(segments) == ["图书馆 今天 开门 了.", "周六 也 开门 吗?"]


def test_restore_marks_a_question_in_its_own_script() -> None:
    """The Arabic question mark closes Arabic text only."""
    arabic = "هل المكتبة مفتوحة اليوم"
    for text, expected in ((arabic, f"{arabic}؟"), ("ist die bibliothek offen", "ist die bibliothek offen?")):
        for mark in "?؟":
            assert _texts(restore_sentence_segments(_words(text), None, [], _FakePipeline([text + mark]))) == [expected]


@pytest.mark.parametrize(
    "reply",
    [
        _TALK.replace(" ", ".\n"),
        ChatReply("the library opened today.\nis it open on saturday?\nwhat a lovely place!", "length"),
        "0:S, 3:Q, 12:E",
        "Die Bibliothek wurde heute geöffnet.",
        "",
        RuntimeError("provider down"),
    ],
    ids=["every word a sentence", "cut off", "numbers", "translated", "empty", "unreachable"],
)
def test_restore_falls_back_to_whispers_segments(reply: str | ChatReply | Exception, log_lines: list[str]) -> None:
    """An unusable reply leaves Whisper's own segments, without invented marks.

    Args:
        reply (str | ChatReply | Exception): The model's reply or failure.
        log_lines (list[str]): Captured loguru messages.
    """
    segments = restore_sentence_segments(_words(_TALK), None, _TALK_SEGMENTS, _FakePipeline([reply]))

    assert _texts(segments) == _TALK_BY_WHISPER
    logged = "\n".join(log_lines)
    assert "keeping Whisper's segments" in logged
    assert "library" not in logged and "provider down" not in logged


def test_restore_fallback_still_splits_on_a_speaker_change() -> None:
    """Whisper's segments are cut where the speaker changes."""
    turns = [
        {"start": 0.0, "end": 2.0, "speaker": "Speaker 1"},
        {"start": 2.0, "end": 13.0, "speaker": "Speaker 2"},
    ]

    segments = restore_sentence_segments(_words(_TALK), turns, _TALK_SEGMENTS, _FakePipeline([]))

    assert [(seg["speaker"], seg["text"]) for seg in segments] == [
        ("Speaker 1", "the library"),
        ("Speaker 2", "opened today is"),
        ("Speaker 2", "it open on saturday what a lovely place"),
    ]


def test_restore_carries_an_unfinished_sentence_into_the_next_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """The last sentence of a window is asked about again, together with what follows.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture for shrinking the window.
    """
    monkeypatch.setattr(sentence_segmentation, "_SEGMENT_WORD_BUDGET", 7)
    fake = _FakePipeline(
        ["the library opened today.\nis it open.", "is it open on saturday?\nwhat a.", "what a lovely place!"]
    )

    segments = restore_sentence_segments(_words(_TALK), None, _TALK_SEGMENTS, fake)

    assert fake.prompts == [
        "the library opened today is it open",
        "is it open on saturday what a",
        "what a lovely place",
    ]
    assert _texts(segments) == ["the library opened today.", "is it open on saturday?", "what a lovely place!"]


def test_restore_cuts_a_sentence_that_would_be_carried_for_too_long(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tail longer than half a window is not sent again, so the requests stay bounded.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture for shrinking the window.
    """
    monkeypatch.setattr(sentence_segmentation, "_SEGMENT_WORD_BUDGET", 7)
    fake = _FakePipeline(["the library.\nopened today is it open.", "on saturday what a lovely place."])

    segments = restore_sentence_segments(_words(_TALK), None, _TALK_SEGMENTS, fake)

    assert len(fake.prompts) == 2
    assert _texts(segments) == ["the library.", "opened today is it open.", "on saturday what a lovely place."]


def test_restore_stops_asking_an_unsuitable_model(monkeypatch: pytest.MonkeyPatch, log_lines: list[str]) -> None:
    """After three unusable replies in a row the rest keeps Whisper's segments.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture for shrinking the window.
        log_lines (list[str]): Captured loguru messages.
    """
    monkeypatch.setattr(sentence_segmentation, "_SEGMENT_WORD_BUDGET", 4)
    words = _words(" ".join(["word"] * 40))
    fake = _FakePipeline([])

    segments = restore_sentence_segments(words, None, [], fake)

    assert len(fake.prompts) == 3
    assert " ".join(_texts(segments)).split() == ["word"] * 40
    assert sum("no further requests" in line for line in log_lines) == 1


def test_restore_counts_only_failures_in_a_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A usable reply starts the count again.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixture for shrinking the window.
    """
    monkeypatch.setattr(sentence_segmentation, "_SEGMENT_WORD_BUDGET", 4)
    fake = _FakePipeline(["", "", "a b c d.", "", "", "a b c d."])

    restore_sentence_segments(_words("a b c d " * 6), None, [], fake)

    assert len(fake.prompts) == 6


def test_restore_does_not_ask_about_text_without_letters() -> None:
    """A run of music notes is neither sent nor held against the model."""
    fake = _FakePipeline([])

    assert _texts(restore_sentence_segments(_words("♪ ♪"), None, [], fake)) == ["♪ ♪"]
    assert fake.prompts == []


def test_restore_returns_empty_without_words() -> None:
    """No word timestamps → empty result (caller keeps existing segments)."""
    assert restore_sentence_segments([], None, [], _FakePipeline([])) == []


def test_restore_does_not_double_punctuate() -> None:
    """A sentence already ending in punctuation gets no extra mark."""
    assert _texts(restore_sentence_segments(_words("hi."), None, [], _FakePipeline(["hi."]))) == ["hi."]


def test_restore_inherits_speaker_and_splits_on_change() -> None:
    """Words are partitioned into contiguous speaker runs before segmenting."""
    turns = [
        {"start": 0.0, "end": 4.0, "speaker": "Speaker 1"},
        {"start": 4.0, "end": 13.0, "speaker": "Speaker 2"},
    ]
    fake = _FakePipeline(["the library opened today.", "is it open on saturday?\nwhat a lovely place!"])

    segments = restore_sentence_segments(_words(_TALK), turns, _TALK_SEGMENTS, fake)

    assert [(seg["speaker"], seg["text"]) for seg in segments] == [
        ("Speaker 1", "the library opened today."),
        ("Speaker 2", "is it open on saturday?"),
        ("Speaker 2", "what a lovely place!"),
    ]


def test_sentence_segment_prompt_takes_the_text() -> None:
    """The shipped prompt has the placeholder the agent fills."""
    prompt = InferencePipeline.load_prompt(InferencePipeline.__new__(InferencePipeline), "sentence_segment")
    assert "some words" in prompt.format(text="some words")
