"""Tests for ``nextext.core.words.WordCounter`` edge cases."""

from collections import Counter

import pytest
import spacy

from nextext.core.words import WordCounter


def _counted(monkeypatch: pytest.MonkeyPatch, language: str, text: str) -> dict[str, int]:
    """Count the words of a text in a language without a spaCy model of its own.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest monkeypatch fixture.
        language (str): Language code of the text.
        text (str): The text to count.

    Returns:
        dict[str, int]: The words and how often each occurs.
    """
    if language != "ar":
        monkeypatch.setattr(WordCounter, "_load_spacy_model", lambda *_args: spacy.blank("xx"))
    counter = WordCounter(text, language)
    counter.text_to_doc()
    counter.lemmatize_doc()
    counter.count_words()
    return dict(counter.word_counts or {})


def test_create_wordcloud_returns_none_when_word_counts_empty() -> None:
    """Empty ``word_counts`` must yield ``None`` rather than crashing.

    The underlying ``wordcloud`` library raises ``ValueError`` when given an
    empty text payload. ``create_wordcloud`` should detect this case (e.g. a
    very short transcript whose tokens were all filtered as stopwords) and
    return ``None`` so the calling pipeline can skip rendering gracefully.
    """
    wc = WordCounter.__new__(WordCounter)
    wc.language = "de"
    wc.font_path = None  # type: ignore[assignment]
    wc.word_counts = Counter()

    assert wc.create_wordcloud() is None


def test_words_are_counted_without_a_lemmatizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The multilingual model has no lemmas; the words themselves are counted then.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest monkeypatch fixture.
    """
    counts = _counted(monkeypatch, "tr", "Yeni kütüphane büyük. Kütüphane güzel, 12 oda var.")

    assert counts == {"yeni": 1, "kütüphane": 2, "büyük": 1, "güzel": 1, "oda": 1, "var": 1}


@pytest.mark.parametrize(
    ("language", "word"),
    [("fa", "می\u200cشوند"), ("fa", "جمله\u0654"), ("ar", "كِتَاب"), ("hi", "किताब")],
)
def test_words_with_joiners_and_vowel_signs_are_counted(
    monkeypatch: pytest.MonkeyPatch, language: str, word: str
) -> None:
    """A zero-width non-joiner or a vowel sign does not make a word something else.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest monkeypatch fixture.
        language (str): Language code of the text.
        word (str): The word to count.
    """
    assert _counted(monkeypatch, language, f"{word} 12 {word}") == {word: 2}
