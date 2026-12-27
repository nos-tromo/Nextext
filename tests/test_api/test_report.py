"""Tests for the PDF report's document (nextext.api.report).

Every job here is invented. The tests read the HTML the PDF is made from, which
needs no native library; the few that paginate it skip where WeasyPrint's are
missing.
"""

from __future__ import annotations

import hashlib
import html
import io
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from PIL import Image

from nextext.api import report, report_style
from nextext.api.jobs import JobState
from nextext.api.report import ReportContext, ReportSection
from nextext.api.report_strings import REPORT_STRINGS
from nextext.api.schemas import JobOptions, JobStatus
from nextext.core import pdf
from nextext.core.face_extraction import FaceCrop, FaceEntry, FacesResult
from nextext.core.outcomes import SKIP_REASONS, Coverage
from nextext.core.visual_context import FrameCaption
from nextext.utils.mappings_loader import load_mappings
from tests.audit_helpers import job_audit

CONTEXT = ReportContext(operator="m.muster", case_ref="123/26", generated_at=datetime(2026, 1, 2, 3, 4, tzinfo=UTC))


def _jpeg(color: tuple[int, int, int] = (120, 140, 160)) -> bytes:
    """Encode a plain picture.

    Args:
        color: Its colour.

    Returns:
        bytes: The JPEG.
    """
    buffer = io.BytesIO()
    Image.new("RGB", (64, 36), color).save(buffer, "JPEG")
    return buffer.getvalue()


def _transcript(**columns: list[str]) -> pd.DataFrame:
    """Build a two-row transcript.

    Args:
        **columns: Columns to add or replace.

    Returns:
        pd.DataFrame: The transcript.
    """
    base: dict[str, list[str]] = {
        "start": ["0:00:00", "0:00:04"],
        "end": ["0:00:03", "0:00:09"],
        "text": ["An invented line.", "Another one."],
    }
    return pd.DataFrame({**base, **columns})


def _faces(**overrides: Any) -> FacesResult:
    """Build a face result with one grouped person.

    Args:
        **overrides: Fields to replace.

    Returns:
        FacesResult: The result.
    """
    best = FaceCrop(time_sec=1.0, box=(1, 2, 30, 40), score=0.9, quality=0.8, jpeg=_jpeg((200, 170, 150)))
    entry = FaceEntry(
        number=1,
        assigned=True,
        appearances=((0.0, 2.0), (6.0, 6.0)),
        detections=3,
        best=best,
        crops=(),
        thumbnail=_jpeg(),
    )
    fields: dict[str, Any] = {
        "outcome": "ok",
        "grouped": True,
        "truncated": False,
        "entries": (entry,),
        "rows": (),
        "frames_sent": 8,
        "tracks_sent": 1,
    }
    return FacesResult(**{**fields, **overrides})


def _state(options: dict[str, Any] | None = None, *, name: str = "clip.mp4", **result: Any) -> JobState:
    """Build a completed job.

    Args:
        options: Its options.
        name: The upload's name.
        **result: Its result, over a plain two-row transcript.

    Returns:
        JobState: The job.
    """
    return JobState(
        job_id="0" * 32,
        owner_id="m.muster",
        file_name=name,
        file_path=Path("clip.mp4"),
        source_file_hash="sha256:" + "ab" * 32,
        options=JobOptions.model_validate(options or {}),
        status=JobStatus.COMPLETED,
        finished_at=datetime(2026, 1, 2, 3, 0, tzinfo=UTC),
        result={"transcript": _transcript(), "resolved_src_lang": "en", "transcript_language": "en", **result},
        audit=job_audit(),
    )


def _silent(options: dict[str, Any] | None = None, **result: Any) -> JobState:
    """Build a completed job whose file held no speech.

    Args:
        options: Its options.
        **result: Further result fields.

    Returns:
        JobState: The job.
    """
    return _state(options, transcript=pd.DataFrame(), skipped=True, skip_reason_code="no_audio_stream", **result)


def _render(state: JobState, *sections: ReportSection, context: ReportContext = CONTEXT) -> str:
    """Render a job's report as HTML.

    Args:
        state: The job.
        *sections: The sections; every available one when none is named.
        context: Who asked for it.

    Returns:
        str: The document's body, without the stylesheet.
    """
    document = report.render_report_html(state, sections or list(ReportSection), context)
    return document.split("</head>", 1)[1]


def _status(state: JobState, analysis: str, *sections: ReportSection) -> tuple[str, str]:
    """Read one row of the analyses table.

    Args:
        state: The job.
        analysis: The analysis, as in the ``analysis_*`` strings.
        *sections: The sections to print; every available one when none is named.

    Returns:
        tuple[str, str]: The row's level and its text.
    """
    label = re.escape(REPORT_STRINGS["en"][f"analysis_{analysis}"])
    match = re.search(rf'<tr class="(\w+)"><th>{label}</th><td>(.*?)</td></tr>', _render(state, *sections))
    assert match is not None, analysis
    return match[1], html.unescape(re.sub(r"<[^>]+>", "", match[2]))


@pytest.fixture(autouse=True)
def _plain_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Name the models and leave captioning at its default.

    Args:
        monkeypatch: The monkeypatch fixture.
    """
    monkeypatch.setenv("INFERENCE_PROVIDER", "vllm")
    monkeypatch.setenv("WHISPER_MODEL", "example-asr")
    monkeypatch.setenv("TEXT_MODEL", "example-text")
    monkeypatch.delenv("NEXTEXT_VISUAL_SUMMARY", raising=False)


FINDING = {
    "hate_speech": True,
    "category": "nationality",
    "confidence": "high",
    "reason": "An invented reason.",
    "text": "An invented quote.",
    "start": "0:00:04",
    "source": "transcript",
}


# --------------------------------------------------------------------------- #
# Wording
# --------------------------------------------------------------------------- #
def test_both_languages_have_the_same_strings_and_placeholders() -> None:
    """A string missing in one language would fail only when that report is printed."""
    english, german = REPORT_STRINGS["en"], REPORT_STRINGS["de"]

    assert english.keys() == german.keys()
    for key, text in english.items():
        assert set(re.findall(r"{(\w+)}", text)) == set(re.findall(r"{(\w+)}", german[key])), key


def test_every_skip_reason_has_a_wording() -> None:
    """A reason the report cannot word would fail the report of exactly that job."""
    assert {f"skip_{reason}" for reason in SKIP_REASONS} <= REPORT_STRINGS["en"].keys()


def test_every_language_has_a_german_name() -> None:
    """The German report names every language Nextext transcribes or translates into."""
    codes = load_mappings("whisper_languages.json").keys() | load_mappings("target_languages.json").keys()

    assert codes <= load_mappings("language_names_de.json").keys()


def test_the_report_follows_the_response_language(monkeypatch: pytest.MonkeyPatch) -> None:
    """Labels, dates and language names switch together.

    Args:
        monkeypatch: The monkeypatch fixture.
    """
    monkeypatch.setenv("RESPONSE_LANGUAGE", "de")

    body = _render(_state())

    assert "Auswertungsbericht" in body
    assert "Az.: 123/26" in body
    assert "Englisch (automatisch erkannt)" in body
    assert "02.01.2026 03:04 (UTC)" in body


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def test_faces_are_available_but_never_a_default() -> None:
    """Pictures of people are printed only when somebody asks for them."""
    state = _state({"faces": True}, summary="Text.", faces=_faces())

    assert report.available_sections(state) == [
        ReportSection.SUMMARY,
        ReportSection.FACES,
        ReportSection.TRANSCRIPT,
    ]
    assert report.default_sections(state) == [ReportSection.SUMMARY, ReportSection.TRANSCRIPT]


def test_a_job_without_any_output_has_no_sections() -> None:
    """A silent recording leaves nothing to print."""
    assert report.available_sections(_silent()) == []


def test_only_the_chosen_sections_are_printed() -> None:
    """A deselected result is named as left out, not shown."""
    state = _state({"summarization": True}, summary="The invented summary.")

    body = _render(state, ReportSection.TRANSCRIPT)

    assert "The invented summary." not in body
    assert "An invented line." in body
    assert _status(state, "summary", ReportSection.TRANSCRIPT) == ("ok", "Available (not included in this report)")
    assert _status(state, "summary") == ("ok", "Available")


# --------------------------------------------------------------------------- #
# Key data
# --------------------------------------------------------------------------- #
def test_the_key_data_names_file_origin_and_models() -> None:
    """Whoever reads the report later can tell what it was made from, and with what."""
    body = _render(_state(summary="Text."))

    for value in ("clip.mp4", "ab" * 32, "English (detected automatically)", "2 segments, up to 0:00:09"):
        assert value in body
    for value in ("2026-01-02 03:00 (UTC)", "2026-01-02 03:04 (UTC)", "m.muster", "example-asr", "example-text"):
        assert value in body


def test_the_title_can_be_chosen_and_stays_text() -> None:
    """A title of the reader's own replaces the default one; the file is named under either."""
    own = report.render_report_html(_state(), [], ReportContext(operator="m.muster", title="Forum <b>Nord</b>"))

    assert (
        '<h1 class="report-title">Forum &lt;b&gt;Nord&lt;/b&gt;</h1><div class="report-subject">clip.mp4</div>' in own
    )
    assert "<title>Forum &lt;b&gt;Nord&lt;/b&gt; \u2013 clip.mp4</title>" in own
    assert '<h1 class="report-title">Analysis report</h1>' in _render(_state())


def test_sections_carry_the_number_their_contents_entry_shows() -> None:
    """Both read alike, and the contents count the findings."""
    body = _render(_state(summary="Text.", hate_speech_findings=[FINDING, FINDING]))

    assert '<a href="#hate_speech"><span class="sec-num">2</span>Hate speech findings (2)</a>' in body
    assert 'id="hate_speech"><span class="sec-num">2</span>Hate speech findings</h2>' in body


def test_the_shared_style_matches_docint() -> None:
    """The file is docint's ``docint/core/state/report_style.py`` byte for byte: change both, then this hash."""
    digest = hashlib.sha256(Path(report_style.__file__).read_bytes()).hexdigest()

    assert digest == "971cd46be27a27d4ea08e8b7fc4cbfb3e038f33b1c4b74db7eaf497ed5163eef"


def test_without_a_case_reference_the_header_names_none() -> None:
    """An empty label would look like a missing value."""
    body = _render(_state(), context=ReportContext(operator="m.muster"))

    assert "running-refnum" not in body


def test_an_unused_language_model_is_not_named() -> None:
    """A plain transcription never reached the language model."""
    assert "example-text" not in _render(_state())


# --------------------------------------------------------------------------- #
# Status of every analysis
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("coverage", "findings", "expected"),
    [
        ({"hate_speech_segments": Coverage(2, 2)}, [], ("ok", "Checked, nothing flagged (2 segments)")),
        ({"hate_speech_segments": Coverage(2, 2)}, [FINDING], ("ok", "1 passage flagged (2 segments checked)")),
        (
            {"hate_speech_segments": Coverage(2, 1), "hate_speech_frames": Coverage(3, 3)},
            [],
            ("gap", "Incomplete, checked: 1 of 2 segments, 3 of 3 images. Nothing flagged there"),
        ),
        ({"hate_speech_segments": Coverage(2, 0)}, [], ("gap", "Not available, the analysis did not complete")),
        ({}, [], ("gap", "Not available, the analysis did not complete")),
    ],
)
def test_a_hate_speech_check_reads_clean_only_when_it_was_complete(
    coverage: dict[str, Coverage], findings: list[dict[str, Any]], expected: tuple[str, str]
) -> None:
    """A sweep that broke off, or whose extent is unknown, never reads as "nothing flagged".

    Args:
        coverage: What the worker recorded.
        findings: The findings.
        expected: The row's level and text.
    """
    state = _state({"hate_speech": True}, coverage=coverage, hate_speech_findings=findings)

    assert _status(state, "hate_speech") == expected


@pytest.mark.parametrize(
    ("coverage", "found", "expected"),
    [
        (Coverage(3, 3), 1, ("ok", "1 entity")),
        (Coverage(3, 3), 0, ("ok", "Checked, none found")),
        (Coverage(3, 2), 1, ("gap", "Incomplete, 2 of 3 text blocks checked. 1 entity")),
        (Coverage(3, 0), 0, ("gap", "Not available, the analysis did not complete")),
        (None, 0, ("gap", "Not available, the analysis did not complete")),
    ],
)
def test_the_entity_status_counts_unanswered_blocks(
    coverage: Coverage | None, found: int, expected: tuple[str, str]
) -> None:
    """An entity service that did not answer is a gap, not an empty result.

    Args:
        coverage: What the worker recorded.
        found: How many entities there are.
        expected: The row's level and text.
    """
    entities = pd.DataFrame([("LOC", "Musterstadt", 2)] * found, columns=pd.Index(["Category", "Entity", "Frequency"]))
    recorded: dict[str, Coverage] = {"entities": coverage} if coverage else {}
    state = _state({"words": True}, coverage=recorded, named_entities=entities)

    assert _status(state, "entities") == expected


def test_what_nobody_asked_for_is_named_as_such() -> None:
    """A missing section must not leave the reader guessing whether the check ran."""
    state = _state({"diarize": False})

    for analysis in ("diarization", "translation", "keyframes", "words", "entities", "hate_speech", "summary"):
        assert _status(state, analysis) == ("off", "Not requested")


def test_a_failed_summary_and_translation_are_gaps() -> None:
    """Both degrade to nothing on an outage; the report says so."""
    state = _state({"task": "translate", "trg_lang": "de", "summarization": True}, summary="")

    assert _status(state, "summary")[0] == "gap"
    assert _status(state, "translation")[0] == "gap"


def test_a_recording_in_the_target_language_needed_no_translation() -> None:
    """The skipped translation is no failure."""
    state = _state({"task": "translate", "trg_lang": "en"})

    assert _status(state, "translation") == ("off", "Not needed, the recording is already in the target language")


def test_a_missing_speaker_split_claims_no_single_speaker() -> None:
    """One speaker and a service that did not answer leave the same transcript."""
    assert _status(_state(), "diarization") == ("ok", "No distinction between several speakers")
    assert _status(_state(transcript=_transcript(speaker=["Speaker 1", "Speaker 2"])), "diarization") == (
        "ok",
        "2 speakers",
    )


def test_a_file_without_speech_says_why() -> None:
    """The reason stands where the transcript would, and nothing reads as checked."""
    state = _silent({"words": True, "hate_speech": True, "summarization": True})

    assert _status(state, "transcription") == ("gap", "No transcript: the file has no audio track")
    for analysis in ("words", "entities", "hate_speech", "summary"):
        assert _status(state, analysis) == ("off", "Not carried out, nothing to analyse")


def test_missing_image_descriptions_are_a_gap_only_when_they_were_wanted() -> None:
    """A text-only model yields no descriptions; a job that asked for none lacks nothing."""
    frames: dict[str, Any] = {"keyframes": [_jpeg()], "keyframe_times": [2.0], "_keyframes_url": "x"}

    wanted = _state({"keyframes": True}, **frames)
    unwanted = _state({"keyframes": True, "visual_context": False}, **frames)

    assert _status(wanted, "keyframes") == ("gap", "1 image, descriptions not available")
    assert _status(unwanted, "keyframes") == ("ok", "1 image, not described")


def test_the_faces_row_follows_the_deployment() -> None:
    """Where faces are switched off the report does not mention them."""
    state = _state()
    assert "Faces" not in _render(state)

    state.faces_mode = "detect"
    assert _status(state, "faces") == ("off", "Not requested")


@pytest.mark.parametrize(
    ("faces", "expected"),
    [
        (_faces(), ("ok", "Person 1")),
        (_faces(entries=()), ("ok", "Checked, no faces found")),
        (_faces(outcome="partial"), ("gap", "Incomplete, part of the video was not checked. Person 1")),
        (_faces(outcome="unavailable", entries=()), ("gap", "Not available, the analysis did not complete")),
        (None, ("gap", "Not available, the analysis did not complete")),
    ],
)
def test_the_faces_status_tells_none_found_from_not_checked(
    faces: FacesResult | None, expected: tuple[str, str]
) -> None:
    """A face service that did not answer is no video without faces.

    Args:
        faces: The stage's result.
        expected: The row's level and text.
    """
    assert _status(_state({"faces": True}, faces=faces), "faces") == expected


# --------------------------------------------------------------------------- #
# Content
# --------------------------------------------------------------------------- #
def test_no_result_text_becomes_markup() -> None:
    """File names, speech and model output are all untrusted."""
    hostile = "<script>x</script><img src=file:///etc/passwd>"
    entities = pd.DataFrame([(hostile, hostile, 1)], columns=pd.Index(["Category", "Entity", "Frequency"]))
    words = pd.DataFrame([(hostile, 1)], columns=pd.Index(["Word", "Frequency"]))
    state = _state(
        name=hostile,
        transcript=_transcript(text=[hostile] * 2, translation=[hostile] * 2, speaker=[hostile, "b"]),
        summary=f"{hostile}\n\n{hostile}",
        hate_speech_findings=[{**FINDING, "text": hostile, "reason": hostile, "translation": hostile}],
        named_entities=entities,
        word_counts=words,
        keyframes=[_jpeg()],
        keyframe_times=[1.0],
        _keyframes_url="x",
        frame_captions=[FrameCaption(time_sec=1.0, caption=hostile)],
    )
    context = ReportContext(operator=hostile, case_ref=hostile)

    document = report.render_report_html(state, list(ReportSection), context)

    assert "<script" not in document
    assert "<img src=file" not in document
    assert set(re.findall(r'<img src="(\w+):', document)) == {"data"}


def test_the_summary_keeps_its_markdown_but_no_links_or_images() -> None:
    """Lists and emphasis are formatted; what could load or link stays text."""
    summary = "**Bold** claim\n\n- point\n\n[label](https://example.invalid) ![pic](https://example.invalid/a.png)"

    body = _render(_state(summary=summary))

    assert "<strong>Bold</strong>" in body
    assert "<li>point</li>" in body
    assert '<a href="https' not in body
    assert "<img" not in body


def test_right_to_left_text_gets_its_direction_per_cell() -> None:
    """A mixed transcript sets the direction where the text needs it."""
    state = _state(transcript=_transcript(text=["متى تفتح المكتبة؟", "12 Zeilen"], translation=["Wann?", "12 lines"]))

    body = _render(state)

    assert '<td class="t-text" dir="rtl">متى' in body
    assert '<td class="t-text">12 Zeilen' in body
    assert '<td class="t-text t-translation" lang="en">Wann?' in body


def test_a_finding_shows_category_confidence_and_place() -> None:
    """The finding can be looked up in the recording from its title bar."""
    body = _render(_state(hate_speech_findings=[{**FINDING, "speaker": "Speaker 2"}]), ReportSection.HATE_SPEECH)

    for value in ("#1", "Nationality", "Confidence: high", "0:00:04 · Speaker 2", "An invented quote."):
        assert value in body


def test_a_finding_from_a_video_image_shows_the_image() -> None:
    """A finding judged from a description is unreadable without the picture it describes."""
    state = _state(
        hate_speech_findings=[{**FINDING, "start": "0:00:04", "source": "frame"}],
        keyframes=[_jpeg()],
        keyframe_times=[4.2],
        _keyframes_url="x",
    )

    body = _render(state, ReportSection.HATE_SPEECH)

    assert "0:00:04 · Video image" in body
    assert "Image description" in body
    assert body.count("<img") == 1


def test_undescribed_images_follow_the_described_ones() -> None:
    """Every sampled image is printed once, with a description where there is one."""
    state = _state(
        keyframes=[_jpeg(), _jpeg(), _jpeg()],
        keyframe_times=[1.0, 2.0, 3.0],
        _keyframes_url="x",
        frame_captions=[FrameCaption(time_sec=2.0, caption="An invented description.")],
    )

    body = _render(state, ReportSection.VISUAL_CONTEXT)

    assert body.count("<img") == 3
    assert body.index("An invented description.") < body.index("Images without a description")


def test_faces_show_their_times() -> None:
    """A span within one second prints as one time."""
    body = _render(_state({"faces": True}, faces=_faces(truncated=True)), ReportSection.FACES)

    assert "0:00:00\u20130:00:02, 0:00:06" in body
    assert "3 sightings" in body
    assert "Only the most prominent faces are shown." in body


def test_an_unfinished_job_has_no_report() -> None:
    """The route refuses earlier; the renderer does not guess."""
    state = _state()
    state.status = JobStatus.RUNNING
    state.result = {}

    with pytest.raises(ValueError, match="completed job"):
        report.render_report_html(state, list(ReportSection), CONTEXT)


# --------------------------------------------------------------------------- #
# The PDF itself
# --------------------------------------------------------------------------- #
def _documents() -> Any:
    """Return WeasyPrint's document factory, skipping where it cannot load.

    Returns:
        Any: The factory.
    """
    try:
        return pdf.load_document_factory()
    except pdf.PdfEngineUnavailableError as exc:
        pytest.skip(str(exc))


def test_the_report_is_a_pdf() -> None:
    """The whole way through the real engine."""
    _documents()

    assert report.render_report_pdf(_state(summary="Text."), list(ReportSection), CONTEXT).startswith(b"%PDF-")


def test_the_ai_notice_is_printed_once_per_page() -> None:
    """The notice belongs in the footer and must not show up in the text as well."""
    document = _documents()(report.render_report_html(_state(summary="Text."), list(ReportSection), CONTEXT)).render()

    def count(box: Any) -> int:
        """Count the notice below one layout box.

        Args:
            box: The box.

        Returns:
            int: Its occurrences.
        """
        own = int(getattr(box, "text", None) == REPORT_STRINGS["en"]["disclaimer"])
        return own + sum(count(child) for child in getattr(box, "children", None) or [])

    assert len(document.pages) >= 3
    assert [count(page._page_box) for page in document.pages] == [1] * len(document.pages)


def _lines(document: Any, css_class: str) -> list[list[tuple[str, float, float]]]:
    """Read the laid-out lines of every element carrying a class.

    WeasyPrint's boxes gain their geometry during layout, not as declared
    attributes, so they are handled as ``Any``.

    Args:
        document: The rendered document.
        css_class: The class of the table cells or blocks to look at.

    Returns:
        list[list[tuple[str, float, float]]]: Per element its lines, each as its
            text and the space it leaves at the left and at the right edge.
    """
    from weasyprint.formatting_structure import boxes

    blocks: list[list[tuple[str, float, float]]] = []
    laid_out: list[Any] = [box for page in document.pages for box in page._page_box.descendants()]
    containers: list[Any] = [box for box in laid_out if isinstance(box, boxes.BlockContainerBox)]
    for block in containers:
        if block.element is None or css_class not in (block.element.get("class") or "").split():
            continue
        left = block.content_box_x()
        lines: list[tuple[str, float, float]] = []
        for line in block.children:
            if not isinstance(line, boxes.LineBox):
                continue
            runs: list[Any] = [box for box in line.descendants() if isinstance(box, boxes.TextBox)]
            if runs:
                start = min(run.position_x for run in runs) - left
                end = left + block.width - max(run.position_x + run.width for run in runs)
                lines.append(("".join(run.text for run in runs), start, end))
        if lines:
            blocks.append(lines)
    return blocks


_LONG_TEXT = (
    "Die ehrenamtlichen Zählteams begingen jeden Monat die nördliche Ästuarroute und hielten die Anzahl der "
    "Watvögel an jedem der zwölf festen Beobachtungspunkte entlang der Uferbefestigung fest. Ihre Aufzeichnungen "
    "beschreiben Gezeitenwechsel, Witterungsverhältnisse und die Naturschutzfortbildungsveranstaltungen, die neue "
    "Ehrenamtliche vor ihrem ersten Einsatz besuchten."
)


def _long_state(text: str = _LONG_TEXT, *, language: str = "de", **result: Any) -> JobState:
    """Build a translated job whose texts each run over several lines.

    Args:
        text: The first row's original text.
        language: The translation's language.
        **result: Further result fields.

    Returns:
        JobState: The job.
    """
    transcript = _transcript(text=[text, "Kurz."], translation=[_LONG_TEXT, "Kurz."])
    return _state(transcript=transcript, transcript_language=language, **result)


def _paginate(state: JobState) -> Any:
    """Lay out a job's whole report.

    Args:
        state: The job.

    Returns:
        Any: The rendered document.
    """
    return _documents()(report.render_report_html(state, list(ReportSection), CONTEXT)).render()


def test_the_pdf_justifies_transcript_translation_and_captions() -> None:
    """Every line but a text's last reaches the right edge, unless one long word fills it: nothing there to stretch."""
    state = _long_state(frame_captions=[FrameCaption(time_sec=1.0, caption=_LONG_TEXT)])
    document = _paginate(state)

    for css_class in ("t-text", "src"):
        inner = [line for block in _lines(document, css_class) for line in block[:-1] if " " in line[0].strip()]
        assert len(inner) > 2, css_class
        assert max(right for _, _, right in inner) < 0.5, css_class
    assert len(_lines(document, "t-translation")[0]) > 2


def test_a_justified_transcript_keeps_its_line_breaks() -> None:
    """A line that ends at a break in the text is not stretched."""
    lines = _lines(_paginate(_long_state(f"Eine kurze Zeile.\n{_LONG_TEXT}")), "t-text")[0]

    assert lines[0][0].strip() == "Eine kurze Zeile."
    assert lines[0][2] > 20


def test_only_machine_written_text_is_hyphenated() -> None:
    """A hyphen added to what was said is one the recording never had."""
    document = _paginate(_long_state())
    from weasyprint.css.properties import INITIAL_VALUES

    hyphen = str(INITIAL_VALUES["hyphenate_character"])
    original, translation = _lines(document, "t-text")[:2]

    assert not any(text.endswith(hyphen) for text, _, _ in original)
    assert any(text.endswith(hyphen) for text, _, _ in translation)


def test_the_translation_is_marked_with_its_own_language() -> None:
    """The report's language would hyphenate a translation by the wrong rules."""
    body = _render(_long_state(language="fr"))

    assert '<td class="t-text t-translation" lang="fr">' in body


def test_right_to_left_transcripts_stay_flush_right() -> None:
    """WeasyPrint would indent a justified right-to-left line by its trailing space."""
    arabic = "وصل الزوار إلى المكتبة الجديدة في الصباح الباكر وتحدثوا عن الكتب القديمة " * 4
    lines = _lines(_paginate(_long_state(arabic.strip())), "t-text")[0]

    assert len(lines) > 2
    assert max(right for _, _, right in lines) < 0.5
    assert max(left for _, left, _ in lines[:-1]) > 1


def test_the_document_fetches_nothing_but_embedded_data(tmp_path: Path) -> None:
    """A file reference that slipped into the HTML is refused, not embedded.

    Args:
        tmp_path: Temporary directory fixture.
    """
    documents = _documents()
    secret = tmp_path / "picture.jpg"
    secret.write_bytes(_jpeg())

    with_file = documents(f'<img src="{secret.as_uri()}">').write_pdf()
    with_data = documents(report._image(_jpeg(), 64)).write_pdf()

    assert b"/Subtype /Image" not in with_file
    assert b"/Subtype /Image" in with_data


def test_a_missing_native_library_is_reported_as_such(monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller can tell "no PDF engine here" from a broken document.

    Args:
        monkeypatch: The monkeypatch fixture.
    """
    monkeypatch.setitem(sys.modules, "weasyprint", None)

    with pytest.raises(pdf.PdfEngineUnavailableError):
        pdf.html_to_pdf("<p>x</p>")
