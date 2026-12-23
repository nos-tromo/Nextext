"""Tests for ``nextext.core.words.WordCounter`` edge cases."""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import arabic_reshaper
import pytest
import spacy
from bidi.algorithm import get_display
from wordcloud import WordCloud

from nextext.core import words
from nextext.core.words import WordCounter
from nextext.utils.font_loader import load_font_file

_AMIRI = "Amiri-Regular.ttf"


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[WordCloud]:
    """Collect every word cloud that gets drawn.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest monkeypatch fixture.

    Returns:
        list[WordCloud]: The clouds, in the order they were created.
    """
    clouds: list[WordCloud] = []

    def record(**options: Any) -> WordCloud:
        """Create a small word cloud and remember it.

        Args:
            **options (Any): The options the code under test passes.

        Returns:
            WordCloud: The created cloud.
        """
        clouds.append(WordCloud(**{**options, "width": 400, "height": 200}))
        return clouds[-1]

    monkeypatch.setattr(words, "WordCloud", record)
    return clouds


@pytest.fixture
def pillow_orders_text(monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
    """Return a switch for whether Pillow joins and orders Arabic script itself.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest monkeypatch fixture.

    Returns:
        Callable[[bool], None]: Sets what Pillow reports about ``fribidi``.
    """

    def switch(present: bool) -> None:
        """Set whether ``fribidi`` is reported as present.

        Args:
            present (bool): What the feature check answers.
        """
        monkeypatch.setattr(words.features, "check", lambda _feature: present)

    return switch


def _counter(language: str, counts: dict[str, int]) -> WordCounter:
    """Build a counter that already holds its word counts.

    Args:
        language (str): Language code of the text.
        counts (dict[str, int]): The words and how often each occurs.

    Returns:
        WordCounter: The counter, without a spaCy model.
    """
    counter = WordCounter.__new__(WordCounter)
    counter.language = language
    counter.font_path = load_font_file(_AMIRI)
    counter.word_counts = Counter(counts)
    return counter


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


@pytest.mark.parametrize(
    ("language", "counts"),
    [
        ("ar", {"مكتبة": 3, "كتاب": 1}),
        ("fa", {"کتابخانه": 3, "گلدان": 1}),
        ("ur", {"لائبریری": 3, "ٹوپی": 1}),
        ("fa", {"کتابخانه": 3, "PDF": 1}),
    ],
)
def test_wordcloud_uses_the_arabic_font_for_arabic_script(
    drawn: list[WordCloud], language: str, counts: dict[str, int]
) -> None:
    """Every language in Arabic script gets the font that has its letters.

    Args:
        drawn (list[WordCloud]): The clouds that were drawn.
        language (str): Language code of the text.
        counts (dict[str, int]): The words and how often each occurs.
    """
    assert _counter(language, counts).create_wordcloud() is not None

    assert Path(drawn[0].font_path).name == _AMIRI


@pytest.mark.parametrize(
    "counts",
    [{"Bibliothek": 3, "Straße": 1}, {"библиотека": 3, "کتابخانه": 1}],
)
def test_wordcloud_keeps_the_default_font_for_other_scripts(drawn: list[WordCloud], counts: dict[str, int]) -> None:
    """The Arabic font lacks other scripts, so a single Arabic word does not choose it.

    Args:
        drawn (list[WordCloud]): The clouds that were drawn.
        counts (dict[str, int]): The words and how often each occurs.
    """
    assert _counter("de", counts).create_wordcloud() is not None

    assert Path(drawn[0].font_path).name != _AMIRI


@pytest.mark.parametrize("word", ["مكتبة", "کتابخانه", "می\u200cشوند"])
def test_wordcloud_leaves_the_order_to_pillow_when_it_can(
    drawn: list[WordCloud], pillow_orders_text: Callable[[bool], None], word: str
) -> None:
    """With ``fribidi`` Pillow orders the letters, so ordering them before would reverse them.

    Args:
        drawn (list[WordCloud]): The clouds that were drawn.
        pillow_orders_text (Callable[[bool], None]): Sets what Pillow can do.
        word (str): The only word of the text.
    """
    pillow_orders_text(True)

    _counter("ar", {word: 2}).create_wordcloud()

    assert list(drawn[0].words_) == [word]


@pytest.mark.parametrize("word", ["مكتبة", "کتابخانه", "می\u200cشوند"])
def test_wordcloud_orders_the_letters_when_pillow_cannot(
    drawn: list[WordCloud], pillow_orders_text: Callable[[bool], None], word: str
) -> None:
    """Without ``fribidi`` Pillow draws letter by letter, so the text comes joined and ordered.

    Args:
        drawn (list[WordCloud]): The clouds that were drawn.
        pillow_orders_text (Callable[[bool], None]): Sets what Pillow can do.
        word (str): The only word of the text.
    """
    pillow_orders_text(False)

    _counter("fa", {word: 2}).create_wordcloud()

    assert list(drawn[0].words_) == [get_display(arabic_reshaper.reshape(word))]


@pytest.mark.parametrize("counts", [{"": 4}, {"a": 2}])
def test_create_wordcloud_returns_none_when_no_word_can_be_drawn(counts: dict[str, int]) -> None:
    """Counts without a drawable word give no cloud instead of failing the job.

    Args:
        counts (dict[str, int]): The words and how often each occurs.
    """
    assert _counter("fa", counts).create_wordcloud() is None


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
