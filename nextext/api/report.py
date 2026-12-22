"""The PDF report: one job's results as a paginated case-file document.

Every other artifact is one result in one file format; the report joins what a
reader needs into one document. Key data and provenance come first, then the
status of every analysis, then the chosen sections, the transcript last as the
record they rest on.

The status table is there because a missing section says nothing by itself: a
check that found nothing, one that broke off half way and one nobody asked for
all leave the same gap. Each is named for what it was
(:class:`nextext.core.outcomes.Coverage` tells the first two apart).

The document is built as HTML and paginated by :mod:`nextext.core.pdf`. Text
from the recording, the models or the upload's name is escaped throughout; the
summary alone is rendered from Markdown, with raw HTML, links, images and
tables switched off.
"""

from __future__ import annotations

import base64
import html
import os
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from functools import lru_cache
from typing import Literal

from markdown_it import MarkdownIt

from nextext.api.jobs import JobState
from nextext.api.report_strings import REPORT_STRINGS, Language
from nextext.api.schemas import HateSpeechFinding, JobResult, TranscriptSegment
from nextext.audit import service_version
from nextext.core.face_extraction import FaceEntry, FacesResult
from nextext.core.outcomes import Coverage
from nextext.core.pdf import html_to_pdf
from nextext.core.visual_context import prepare_frame
from nextext.pipeline import should_translate
from nextext.utils.env_cfg import load_language_env, load_visual_summary_env, load_whisper_env
from nextext.utils.mappings_loader import language_name_from_code, load_mappings

__all__ = [
    "REPORT_ARTIFACT",
    "ReportContext",
    "ReportSection",
    "available_sections",
    "default_sections",
    "parse_sections",
    "render_report_html",
    "render_report_pdf",
]

REPORT_ARTIFACT = "report.pdf"

# Longest edge of the embedded pictures, enough for the size each prints at.
_KEYFRAME_MAX_SIDE = 800
_GRID_FRAME_MAX_SIDE = 400
_FACE_MAX_SIDE = 400
# A transcript row up to this many characters per cell moves to the next page
# whole; a longer one may split, or it would leave the page before it half empty.
_KEEP_TOGETHER_CHARS = 700
_RUNNING_NAME_CHARS = 70
_EN_DASH = "\u2013"


class ReportSection(StrEnum):
    """The report's optional sections, in the order they are printed."""

    SUMMARY = "summary"
    HATE_SPEECH = "hate_speech"
    VISUAL_CONTEXT = "visual_context"
    FACES = "faces"
    WORDS = "words"
    TRANSCRIPT = "transcript"


@dataclass(frozen=True)
class ReportContext:
    """What the report says about the request that made it.

    Attributes:
        operator: Who asked for the report.
        case_ref: The case reference stated as the request's purpose, printed
            in the header of every page.
        generated_at: When the report was made.
    """

    operator: str
    case_ref: str | None = None
    generated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


def available_sections(state: JobState) -> list[ReportSection]:
    """List the sections a job's results can fill, in print order.

    Args:
        state: The completed job.

    Returns:
        list[ReportSection]: The sections with something to show.
    """
    result = state.snapshot().result
    if result is None:
        return []
    filled = {
        ReportSection.SUMMARY: bool(result.summary and result.summary.strip()),
        ReportSection.HATE_SPEECH: bool(result.hate_speech_findings),
        ReportSection.VISUAL_CONTEXT: bool(result.frame_captions or result.keyframes_url),
        ReportSection.FACES: bool(result.faces and result.faces.entries),
        ReportSection.WORDS: bool(result.word_counts or result.named_entities),
        ReportSection.TRANSCRIPT: bool(result.transcript),
    }
    return [section for section in ReportSection if filled[section]]


def default_sections(state: JobState) -> list[ReportSection]:
    """List the sections of a report nobody chose the sections of.

    Faces are left out: they are printed only when asked for by name.

    Args:
        state: The completed job.

    Returns:
        list[ReportSection]: Every available section but the faces.
    """
    return [section for section in available_sections(state) if section is not ReportSection.FACES]


def parse_sections(raw: str) -> list[ReportSection]:
    """Parse the ``sections`` query parameter.

    Args:
        raw: Comma-separated section names.

    Returns:
        list[ReportSection]: The named sections in print order, once each.

    Raises:
        ValueError: When a name is unknown or none is given.
    """
    names = {name.strip() for name in raw.split(",") if name.strip()}
    if not names or not names <= {section.value for section in ReportSection}:
        raise ValueError("Unknown report section.")
    return [section for section in ReportSection if section.value in names]


def render_report_pdf(state: JobState, sections: Collection[ReportSection], context: ReportContext) -> bytes:
    """Render a job's report as a PDF.

    Args:
        state: The completed job.
        sections: The sections to print; one the job has no results for is
            left out.
        context: Who asked for the report, and under which case reference.

    Returns:
        bytes: The PDF.

    Raises:
        PdfEngineUnavailableError: When WeasyPrint's native libraries are missing.
    """
    return html_to_pdf(render_report_html(state, sections, context))


def render_report_html(state: JobState, sections: Collection[ReportSection], context: ReportContext) -> str:
    """Render a job's report as the self-contained HTML the PDF is made from.

    Args:
        state: The completed job.
        sections: The sections to print; one the job has no results for is
            left out.
        context: Who asked for the report, and under which case reference.

    Returns:
        str: The complete document, styles and images inlined.

    Raises:
        ValueError: When the job has not completed.
    """
    result = state.snapshot().result
    if result is None:
        raise ValueError("Only a completed job has a report.")
    return _Report(state, result, sections, context, load_language_env().code).render()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _esc(value: object) -> str:
    """Escape a value for HTML text and attributes.

    Args:
        value: The value; ``None`` becomes the empty string.

    Returns:
        str: The escaped text.
    """
    return "" if value is None else html.escape(str(value))


def _dir(text: str) -> str:
    """Return the ``dir`` attribute a text needs, judged by its first strong character.

    Args:
        text: The text of one element.

    Returns:
        str: ``' dir="rtl"'`` for right-to-left text, else ``""``.
    """
    for char in text:
        direction = unicodedata.bidirectional(char)
        if direction in ("R", "AL"):
            return ' dir="rtl"'
        if direction == "L":
            return ""
    return ""


def _source_text(text: str) -> str:
    """Render source text as a block with its own writing direction.

    Args:
        text: Text from the recording or a model.

    Returns:
        str: A ``<div class="src">`` element.
    """
    return f'<div class="src"{_dir(text)}>{_esc(text.strip())}</div>'


def _clock(seconds: float) -> str:
    """Render an offset the way transcript times read (``H:MM:SS``).

    Args:
        seconds: Seconds from the start of the recording.

    Returns:
        str: The time stamp.
    """
    return str(timedelta(seconds=max(0, round(seconds))))


def _image(jpeg: bytes, max_side: int) -> str:
    """Embed a JPEG, scaled down to the size it prints at.

    Args:
        jpeg: The encoded picture.
        max_side: Its longest edge in the report, in pixels.

    Returns:
        str: An ``<img>`` element with a ``data:`` URI.
    """
    data = base64.b64encode(prepare_frame(jpeg, max_side=max_side)).decode("ascii")
    return f'<img src="data:image/jpeg;base64,{data}" alt="">'


@lru_cache(maxsize=1)
def _markdown() -> MarkdownIt:
    """Build the summary's Markdown renderer.

    Raw HTML is escaped, and links and images stay text: the summary is written
    by a model from what was said in the recording, so nothing in it may load a
    file or put a live link into the document. CommonMark has no tables.

    Returns:
        MarkdownIt: The configured renderer.
    """
    return MarkdownIt("commonmark", {"html": False}).disable(["link", "image", "autolink", "reference"])


Level = Literal["ok", "gap", "off"]


@dataclass(frozen=True)
class _Status:
    """One row of the analyses table.

    Attributes:
        key: The analysis, as in the ``analysis_*`` strings.
        text: What came of it.
        level: ``ok`` for a finished analysis, ``gap`` for one that is missing
            or incomplete, ``off`` for one that was not asked for or not needed.
        section: The section that shows its results, if one does.
    """

    key: str
    text: str
    level: Level
    section: ReportSection | None = None


class _Report:
    """Builds the document for one job; one instance per render."""

    def __init__(
        self,
        state: JobState,
        result: JobResult,
        sections: Collection[ReportSection],
        context: ReportContext,
        language: Language,
    ) -> None:
        """Collect what the document is built from.

        Args:
            state: The completed job.
            result: Its serialized result.
            sections: The sections asked for.
            context: The request's operator, case reference and time.
            language: The language of the report's own words.
        """
        self.state = state
        self.result = result
        self.context = context
        self.language: Language = language
        self.strings = REPORT_STRINGS[language]
        self.available = available_sections(state)
        self.sections = [section for section in self.available if section in sections]
        faces = state.result.get("faces")
        self.faces: FacesResult | None = faces if isinstance(faces, FacesResult) else None
        self.has_translation = any(segment.translation for segment in result.transcript)
        self.speakers = list(dict.fromkeys(s.speaker for s in result.transcript if s.speaker))
        self.frames = self._timed_frames()

    # -- wording ----------------------------------------------------------- #
    def t(self, key: str, **values: object) -> str:
        """Return one of the report's strings.

        Args:
            key: Its name in :data:`REPORT_STRINGS`.
            **values: Values for its placeholders.

        Returns:
            str: The string, not escaped.
        """
        return self.strings[key].format(**values)

    def number(self, value: int) -> str:
        """Format a count with the language's thousands separator.

        Args:
            value: The count.

        Returns:
            str: The formatted count.
        """
        return f"{value:,}".replace(",", self.strings["thousands"])

    def count(self, key: str, value: int) -> str:
        """Return a counted noun in the right number.

        Args:
            key: The string's name without ``_one`` / ``_other``.
            value: The count.

        Returns:
            str: For example ``12 segments``.
        """
        return self.t(f"{key}_{'one' if value == 1 else 'other'}", n=self.number(value))

    def language_name(self, code: str | None) -> str:
        """Name a language in the report's language.

        Args:
            code: Its ISO 639-1 code.

        Returns:
            str: The name, or the code itself when it is unknown.
        """
        if not code:
            return _EN_DASH
        if self.language == "de":
            names = load_mappings("language_names_de.json")
            name = names.get(code) or names.get(code.lower().split("-", 1)[0])
            if name:
                return name
        return language_name_from_code(code, default=code)

    # -- data -------------------------------------------------------------- #
    def _timed_frames(self) -> list[tuple[float | None, bytes]]:
        """Pair the sampled keyframes with their times.

        Returns:
            list[tuple[float | None, bytes]]: ``(seconds, JPEG)`` in clip
                order; the time is ``None`` when the job did not record it.
        """
        frames: list[bytes] = list(self.state.result.get("keyframes") or [])
        times: list[float] = list(self.state.result.get("keyframe_times") or [])
        if len(times) != len(frames):
            return [(None, frame) for frame in frames]
        return list(zip(times, frames, strict=True))

    def _coverage(self, key: str) -> Coverage:
        """Return how much of its input an analysis judged.

        Args:
            key: The analysis, as the job worker names it.

        Returns:
            Coverage: The counts; all zero when none were recorded, which reads
                as "not judged" rather than as a clean result.
        """
        coverage = (self.state.result.get("coverage") or {}).get(key)
        return coverage if isinstance(coverage, Coverage) else Coverage()

    # -- document ---------------------------------------------------------- #
    def render(self) -> str:
        """Assemble the document.

        Returns:
            str: The complete HTML.
        """
        renderers = {
            ReportSection.SUMMARY: self._summary,
            ReportSection.HATE_SPEECH: self._hate_speech,
            ReportSection.VISUAL_CONTEXT: self._visual_context,
            ReportSection.FACES: self._faces,
            ReportSection.WORDS: self._words,
            ReportSection.TRANSCRIPT: self._transcript,
        }
        parts = [self._running(), self._head(), self._key_data(), self._analyses(), self._contents()]
        for number, section in enumerate(self.sections, start=1):
            first = " first" if number == 1 else ""
            parts.append(
                f'<section class="{section.value}{first}"><h2 id="{section.value}"><span class="no">{number}</span>'
                f"{_esc(self.t(f'section_{section.value}'))}</h2>{renderers[section]()}</section>"
            )
        name = self.state.file_name
        return (
            f'<!DOCTYPE html>\n<html lang="{self.language}">\n<head>\n<meta charset="utf-8">\n'
            f"<title>{_esc(self.t('title'))} {_EN_DASH} {_esc(name)}</title>\n"
            f"<style>{_STYLE.replace('__PAGE__', self.t('page'))}</style>\n</head>\n"
            f"<body>\n{''.join(parts)}\n</body>\n</html>\n"
        )

    def _running(self) -> str:
        """Build the elements the page margins repeat: file name, case reference, AI notice.

        Returns:
            str: The running elements.
        """
        name = self.state.file_name
        if len(name) > _RUNNING_NAME_CHARS:
            name = f"{name[: _RUNNING_NAME_CHARS - 1]}…"
        case_ref = self.context.case_ref
        case = f'<div class="run-case">{_esc(self.t("case_ref"))}: {_esc(case_ref)}</div>' if case_ref else ""
        disclaimer = f'<div class="run-disclaimer">{_esc(self.t("disclaimer"))}</div>'
        return f'<div class="run-name">{_esc(name)}</div>{case}{disclaimer}'

    def _head(self) -> str:
        """Build the title block.

        Returns:
            str: Title and file name.
        """
        return f'<header><h1>{_esc(self.t("title"))}</h1><p class="file">{_esc(self.state.file_name)}</p></header>'

    def _key_data(self) -> str:
        """Build the key-data table: the file, its processing and what processed it.

        Returns:
            str: The table with its heading.
        """
        result, options = self.result, self.state.options
        rows: list[tuple[str, str]] = [(self.t("file"), _esc(self.state.file_name))]
        if self.state.source_file_hash:
            digest = self.state.source_file_hash.removeprefix("sha256:")
            rows.append((self.t("sha256"), f'<span class="mono">{_esc(digest)}</span>'))
        if result.transcript:
            name = self.language_name(result.resolved_src_lang)
            detected = options.src_lang is None and result.resolved_src_lang
            rows.append((self.t("source_language"), _esc(self.t("detected", language=name) if detected else name)))
            if self.has_translation:
                rows.append((self.t("translated_to"), _esc(self.language_name(result.transcript_language))))
            extent = self.count("segments", len(result.transcript))
            end = result.transcript[-1].end
            rows.append((self.t("extent"), _esc(self.t("extent_until", segments=extent, end=end) if end else extent)))
        if self.state.finished_at:
            rows.append((self.t("processed_at"), _esc(self._timestamp(self.state.finished_at))))
        rows.append((self.t("generated_at"), _esc(self._timestamp(self.context.generated_at))))
        rows.append((self.t("operator"), _esc(self.context.operator)))
        rows.append((self.t("software"), f"Nextext {_esc(service_version())}"))
        rows.extend((label, _esc(model)) for label, model in self._models())
        body = "".join(f"<tr><th>{_esc(label)}</th><td>{value}</td></tr>" for label, value in rows)
        return f'<h3 class="front">{_esc(self.t("key_data"))}</h3><table class="facts">{body}</table>'

    def _timestamp(self, moment: datetime) -> str:
        """Format a moment in UTC.

        Args:
            moment: An aware timestamp.

        Returns:
            str: Date and time, marked as UTC.
        """
        return moment.astimezone(UTC).strftime(self.strings["datetime"])

    def _models(self) -> list[tuple[str, str]]:
        """Name the configured models the job used.

        Jobs live and die with the backend process, so the configuration a
        report reads is the one its job ran under.

        Returns:
            list[tuple[str, str]]: ``(label, model)`` pairs.
        """
        models: list[tuple[str, str]] = []
        if self.result.transcript:
            try:
                models.append((self.t("model_asr"), load_whisper_env().model))
            except RuntimeError:  # An incomplete configuration names no model.
                pass
        text_model = os.getenv("TEXT_MODEL", "").strip()
        used = self.has_translation or self.result.summary or self.result.frame_captions
        if text_model and (used or self.state.options.hate_speech):
            models.append((self.t("model_text"), text_model))
        return models

    # -- status of every analysis ------------------------------------------ #
    def _analyses(self) -> str:
        """Build the table that says what came of every analysis.

        Returns:
            str: The table with its heading.
        """
        rows: list[str] = []
        for status in self._statuses():
            text = _esc(status.text)
            omitted = status.section in self.available and status.section not in self.sections
            if omitted:
                text += f' <span class="omitted">({_esc(self.t("status_omitted"))})</span>'
            rows.append(
                f'<tr class="{status.level}"><th>{_esc(self.t(f"analysis_{status.key}"))}</th><td>{text}</td></tr>'
            )
        return f'<h3 class="front">{_esc(self.t("analyses"))}</h3><table class="facts">{"".join(rows)}</table>'

    def _statuses(self) -> list[_Status]:
        """Work out the status of every analysis, in pipeline order.

        Faces are listed only where the deployment offers them or the job has
        them, like their tab in the SPA.

        Returns:
            list[_Status]: One entry per analysis.
        """
        statuses = [self._transcription_status(), self._diarization_status(), self._translation_status()]
        statuses.append(self._keyframes_status())
        if self.state.options.faces or self.state.faces_mode != "off":
            statuses.append(self._faces_status())
        statuses.extend([self._summary_status(), self._words_status(), self._entities_status()])
        statuses.append(self._hate_speech_status())
        return statuses

    def _transcription_status(self) -> _Status:
        """Report the transcript, or why there is none.

        Returns:
            _Status: The transcription's row.
        """
        if self.result.transcript:
            text = self.count("segments", len(self.result.transcript))
            return _Status("transcription", text, "ok", ReportSection.TRANSCRIPT)
        reason = self.t(f"skip_{self.result.skip_reason_code or 'unknown'}")
        return _Status("transcription", self.t("status_no_transcript", reason=reason), "gap")

    def _diarization_status(self) -> _Status:
        """Report the speakers told apart.

        One speaker and a service that did not answer leave the same
        transcript, so the wording claims neither.

        Returns:
            _Status: The speaker recognition's row.
        """
        if not self.state.options.diarize:
            return _Status("diarization", self.t("status_off"), "off")
        if not self.result.transcript:
            return _Status("diarization", self.t("status_no_input"), "off")
        if not self.speakers:
            return _Status("diarization", self.t("status_single_speaker"), "ok")
        return _Status("diarization", self.count("speakers", len(self.speakers)), "ok")

    def _translation_status(self) -> _Status:
        """Report the translation.

        Returns:
            _Status: The translation's row.
        """
        options = self.state.options
        if options.task != "translate":
            return _Status("translation", self.t("status_off"), "off")
        if not self.result.transcript:
            return _Status("translation", self.t("status_no_input"), "off")
        if self.has_translation:
            name = self.language_name(self.result.transcript_language)
            return _Status("translation", name, "ok", ReportSection.TRANSCRIPT)
        if not should_translate(options.task, self.result.resolved_src_lang, options.trg_lang):
            return _Status("translation", self.t("status_same_language"), "off")
        return _Status("translation", self.t("status_unavailable"), "gap")

    def _keyframes_status(self) -> _Status:
        """Report the sampled images and how many were described.

        Returns:
            _Status: The keyframes' row.
        """
        if not self.state.options.keyframes:
            return _Status("keyframes", self.t("status_off"), "off")
        if not self.frames:
            return _Status("keyframes", self.t("status_no_frames"), "off")
        frames = self.count("frames", len(self.frames))
        described = len(self.result.frame_captions or [])
        if described:
            text = self.t("status_frames", frames=frames, described=self.number(described))
        elif self.state.options.visual_context and load_visual_summary_env().enabled:
            text = self.t("status_frames_failed", frames=frames)
            return _Status("keyframes", text, "gap", ReportSection.VISUAL_CONTEXT)
        else:
            text = self.t("status_frames_undescribed", frames=frames)
        return _Status("keyframes", text, "ok", ReportSection.VISUAL_CONTEXT)

    def _faces_status(self) -> _Status:
        """Report the face detection.

        Returns:
            _Status: The faces' row.
        """
        if not self.state.options.faces:
            return _Status("faces", self.t("status_off"), "off")
        if self.faces is None or self.faces.outcome == "unavailable":
            return _Status("faces", self.t("status_unavailable"), "gap")
        entries = self.faces.entries
        found = ", ".join(self._face_name(entry) for entry in entries[:3]) + (" …" if len(entries) > 3 else "")
        if self.faces.outcome == "partial":
            text = self.t("status_faces_partial", found=found).strip()
            return _Status("faces", text, "gap", ReportSection.FACES)
        if not entries:
            return _Status("faces", self.t("status_faces_none"), "ok")
        return _Status("faces", found, "ok", ReportSection.FACES)

    def _summary_status(self) -> _Status:
        """Report the summary.

        Returns:
            _Status: The summary's row.
        """
        if not self.state.options.summarization:
            return _Status("summary", self.t("status_off"), "off")
        if ReportSection.SUMMARY in self.available:
            return _Status("summary", self.t("status_done"), "ok", ReportSection.SUMMARY)
        if not self.result.transcript and not self.result.frame_captions:
            return _Status("summary", self.t("status_no_input"), "off")
        return _Status("summary", self.t("status_unavailable"), "gap")

    def _words_status(self) -> _Status:
        """Report the word count.

        Returns:
            _Status: The word frequency's row.
        """
        if not self.state.options.words:
            return _Status("words", self.t("status_off"), "off")
        if not self.result.transcript:
            return _Status("words", self.t("status_no_input"), "off")
        words = self.result.word_counts
        if not words:
            return _Status("words", self.t("status_words_none"), "ok")
        return _Status("words", self.t("status_words", n=self.number(len(words))), "ok", ReportSection.WORDS)

    def _entities_status(self) -> _Status:
        """Report the entities, and how much of the text was searched for them.

        Returns:
            _Status: The entities' row.
        """
        if not self.state.options.words:
            return _Status("entities", self.t("status_off"), "off")
        if not self.result.transcript:
            return _Status("entities", self.t("status_no_input"), "off")
        entities = self.result.named_entities or []
        coverage = self._coverage("entities")
        section = ReportSection.WORDS if entities else None
        if coverage.judged == 0:
            return _Status("entities", self.t("status_unavailable"), "gap", section)
        found = self.count("status_entities", len(entities)) if entities else self.t("status_entities_none")
        if coverage.judged < coverage.total:
            text = self.t(
                "status_entities_partial",
                judged=self.number(coverage.judged),
                total=self.number(coverage.total),
                found=self.count("status_entities", len(entities)),
            )
            return _Status("entities", text, "gap", section)
        return _Status("entities", found, "ok", section)

    def _hate_speech_status(self) -> _Status:
        """Report the hate-speech check: what was judged, and how much was flagged.

        Returns:
            _Status: The hate-speech check's row.
        """
        if not self.state.options.hate_speech:
            return _Status("hate_speech", self.t("status_off"), "off")
        if not self.result.transcript and not self.result.frame_captions:
            return _Status("hate_speech", self.t("status_no_input"), "off")
        findings = self.result.hate_speech_findings or []
        section = ReportSection.HATE_SPEECH if findings else None
        parts = {"segments": self._coverage("hate_speech_segments"), "frames": self._coverage("hate_speech_frames")}
        parts = {unit: coverage for unit, coverage in parts.items() if coverage.total}
        judged = sum(coverage.judged for coverage in parts.values())
        flagged = self.count("flagged", len(findings)) if findings else self.t("flagged_zero")
        if judged == 0:
            return _Status("hate_speech", self.t("status_unavailable"), "gap", section)
        if judged < sum(coverage.total for coverage in parts.values()):
            scope = ", ".join(
                self.t(
                    f"scope_{unit}",
                    n=self.t("of", judged=self.number(coverage.judged), total=self.number(coverage.total)),
                )
                for unit, coverage in parts.items()
            )
            return _Status("hate_speech", self.t("status_hate_partial", scope=scope, flagged=flagged), "gap", section)
        scope = ", ".join(self.count(unit, coverage.total) for unit, coverage in parts.items())
        if findings:
            return _Status("hate_speech", self.t("status_hate_found", flagged=flagged, scope=scope), "ok", section)
        return _Status("hate_speech", self.t("status_hate_none", scope=scope), "ok")

    # -- sections ---------------------------------------------------------- #
    def _contents(self) -> str:
        """Build the list of sections with their page numbers.

        Returns:
            str: The contents, empty for fewer than two sections.
        """
        if len(self.sections) < 2:
            return ""
        items = "".join(
            f'<li><a href="#{section.value}"><span class="no">{number}</span>'
            f"{_esc(self.t(f'section_{section.value}'))}</a></li>"
            for number, section in enumerate(self.sections, start=1)
        )
        return f'<nav><h3 class="front">{_esc(self.t("contents"))}</h3><ul>{items}</ul></nav>'

    def _basis(self, *, captions: bool = False) -> str:
        """Say which text an analysis worked on.

        Args:
            captions: Whether it also read the image descriptions.

        Returns:
            str: A muted line.
        """
        sources: list[str] = []
        if self.result.transcript:
            language = self.language_name(self.result.transcript_language)
            sources.append(
                self.t("source_translation", language=language) if self.has_translation else self.t("source_transcript")
            )
        if captions and self.result.frame_captions:
            sources.append(self.t("source_captions"))
        if not sources:
            return ""
        return f'<p class="basis">{_esc(self.t("basis", sources=self.t("and").join(sources)))}</p>'

    def _summary(self) -> str:
        """Render the summary.

        Returns:
            str: The section's body.
        """
        text = self.result.summary or ""
        return f'{self._basis(captions=True)}<div class="prose"{_dir(text)}>{_markdown().render(text)}</div>'

    def _hate_speech(self) -> str:
        """Render the findings, numbered, in the order of the job's result.

        Returns:
            str: The section's body.
        """
        findings = self.result.hate_speech_findings or []
        items = "".join(self._finding(number, finding) for number, finding in enumerate(findings, start=1))
        return f'<p class="basis">{_esc(self.t("hate_intro"))}</p>{items}'

    def _finding(self, number: int, finding: HateSpeechFinding) -> str:
        """Render one finding as a table under a repeating title bar.

        Args:
            number: Its position in the section.
            finding: The finding.

        Returns:
            str: The table.
        """
        framed = finding.source == "frame"
        category = self.strings.get(f"hate_category_{finding.category}", finding.category)
        confidence = self.t("confidence", level=self.t(f"confidence_{finding.confidence}"))
        where = [part for part in (finding.start, self.t("hate_frame") if framed else finding.speaker) if part]
        rows = [(self.t("description" if framed else "quote"), _source_text(finding.text))]
        if finding.translation:
            rows.append((self.t("translation"), _source_text(finding.translation)))
        if finding.reason:
            rows.append((self.t("reason"), _source_text(finding.reason)))
        picture = self._frame_at(finding.start) if framed else None
        if picture is not None:
            rows.insert(0, (self.t("hate_frame"), _image(picture, _KEYFRAME_MAX_SIDE)))
        body = "".join(f"<tr><th>{_esc(label)}</th><td>{value}</td></tr>" for label, value in rows)
        return (
            '<table class="finding"><colgroup><col class="label"><col></colgroup>'
            f'<thead><tr><td colspan="2"><span class="no">#{number}</span>'
            f'<span class="tag">{_esc(category)}</span><span class="tag {finding.confidence}">{_esc(confidence)}</span>'
            f'<span class="where">{_esc(" · ".join(where))}</span></td></tr></thead><tbody>{body}</tbody></table>'
        )

    def _frame_at(self, start: str | None) -> bytes | None:
        """Find the keyframe a finding was judged from, by its printed time.

        Args:
            start: The finding's time.

        Returns:
            bytes | None: The JPEG, or ``None`` when no frame has that time.
        """
        return next((jpeg for time, jpeg in self.frames if time is not None and _clock(time) == start), None)

    def _visual_context(self) -> str:
        """Render the keyframes: the described ones beside their text, the rest as a grid.

        Returns:
            str: The section's body.
        """
        captions = self.result.frame_captions or []
        pictures = {time: jpeg for time, jpeg in self.frames if time is not None}
        rows: list[str] = []
        for caption in captions:
            jpeg = pictures.pop(caption.time_sec, None)
            picture = _image(jpeg, _KEYFRAME_MAX_SIDE) if jpeg is not None else ""
            rows.append(
                f'<tr><td class="pic">{picture}</td><td><div class="when">{_clock(caption.time_sec)}</div>'
                f"{_source_text(caption.caption)}</td></tr>"
            )
        described = f'<table class="frames">{"".join(rows)}</table>' if rows else ""
        rest = [(time, jpeg) for time, jpeg in self.frames if time is None or time in pictures]
        if not rest:
            return described
        grid = "".join(
            f"<figure>{_image(jpeg, _GRID_FRAME_MAX_SIDE)}"
            f"<figcaption>{_clock(time) if time is not None else ''}</figcaption></figure>"
            for time, jpeg in rest
        )
        heading = f"<h3>{_esc(self.t('frames_undescribed'))}</h3>" if rows else ""
        return f'{described}{heading}<div class="grid">{grid}</div>'

    def _face_name(self, entry: FaceEntry) -> str:
        """Name an entry as the SPA does.

        Args:
            entry: The face entry.

        Returns:
            str: ``Person N`` when grouped, else ``Face N``.
        """
        return self.t("person" if entry.assigned else "face", n=entry.number)

    def _faces(self) -> str:
        """Render every face entry with its best picture and its times.

        Returns:
            str: The section's body.
        """
        if self.faces is None:
            return ""
        notes = [self.t("faces_intro")]
        if self.faces.outcome == "partial":
            notes.append(self.t("faces_partial"))
        if self.faces.truncated:
            notes.append(self.t("faces_truncated"))
        rows = "".join(
            f'<tr><td class="pic">{_image(entry.best.jpeg, _FACE_MAX_SIDE)}</td><td>'
            f'<div class="when">{_esc(self._face_name(entry))}</div>'
            f'<div class="meta">{_esc(self.count("sightings", entry.detections))}</div>'
            f"<div>{_esc(self.t('on_screen'))}: {self._spans(entry.appearances)}</div></td></tr>"
            for entry in self.faces.entries
        )
        return f'<p class="basis">{_esc(" ".join(notes))}</p><table class="frames faces">{rows}</table>'

    @staticmethod
    def _spans(appearances: Iterable[tuple[float, float]]) -> str:
        """List the times an entry was on screen.

        Args:
            appearances: ``(start, end)`` spans in seconds.

        Returns:
            str: The spans; one that starts and ends in the same second is a
                single time.
        """
        spans: list[str] = []
        for start, end in appearances:
            first, last = _clock(start), _clock(end)
            spans.append(first if first == last else f"{first}{_EN_DASH}{last}")
        return ", ".join(spans)

    def _words(self) -> str:
        """Render the entities by category and the most frequent words as bars.

        Returns:
            str: The section's body.
        """
        parts = [self._basis()]
        groups: defaultdict[str, list[tuple[str, int]]] = defaultdict(list)
        for entity in self.result.named_entities or []:
            groups[entity.category].append((entity.entity, entity.frequency))
        if groups:
            ordered = sorted(groups.items(), key=lambda group: -sum(count for _, count in group[1]))
            rows = "".join(self._entity_row(category, entities) for category, entities in ordered)
            parts.append(
                f"<h3>{_esc(self.t('entities'))}</h3>"
                f'<table class="entities"><thead><tr><th>{_esc(self.t("category"))}</th>'
                f"<th>{_esc(self.t('entities_mentions'))}</th></tr></thead><tbody>{rows}</tbody></table>"
            )
        words = self.result.word_counts or []
        if words:
            peak = max(word.count for word in words)
            half = (len(words) + 1) // 2
            columns = "".join(
                '<td><table class="bars">'
                + "".join(
                    f'<tr><td class="word"{_dir(word.word)}>{_esc(word.word)}</td><td class="track">'
                    f'<div class="bar" style="width:{max(1.0, 100 * word.count / peak):.1f}%"></div></td>'
                    f'<td class="num">{self.number(word.count)}</td></tr>'
                    for word in column
                )
                + "</table></td>"
                for column in (words[:half], words[half:])
            )
            parts.append(
                f'<div class="words-block"><h3>{_esc(self.t("frequent_words"))}</h3>'
                f'<table class="pair"><tr>{columns}</tr></table></div>'
            )
        return "".join(parts)

    def _entity_row(self, category: str, entities: list[tuple[str, int]]) -> str:
        """Render one category's entities, most mentioned first.

        Args:
            category: The entity service's label, e.g. ``PERSON``.
            entities: ``(entity, mentions)`` pairs.

        Returns:
            str: The table row.
        """
        label = self.strings.get(f"entity_{category.lower()}", category)
        listed = ", ".join(
            f"<bdi>{_esc(name)}</bdi>&nbsp;({self.number(count)})"
            for name, count in sorted(entities, key=lambda entity: (-entity[1], entity[0].casefold()))
        )
        return f"<tr><td>{_esc(label)}</td><td>{listed}</td></tr>"

    def _transcript(self) -> str:
        """Render the transcript, the translation beside it when there is one.

        Returns:
            str: The section's body.
        """
        head = [f'<th class="time">{_esc(self.t("time"))}</th>']
        if self.speakers:
            head.append(f'<th class="speaker">{_esc(self.t("speaker"))}</th>')
        if self.has_translation:
            source = self.language_name(self.result.resolved_src_lang)
            target = self.language_name(self.result.transcript_language)
            head.append(f"<th>{_esc(self.t('original', language=source))}</th>")
            head.append(f"<th>{_esc(self.t('translation_to', language=target))}</th>")
        else:
            head.append(f"<th>{_esc(self.t('text'))}</th>")
        rows = "".join(self._segment(segment) for segment in self.result.transcript)
        return f'<table class="transcript"><thead><tr>{"".join(head)}</tr></thead><tbody>{rows}</tbody></table>'

    def _segment(self, segment: TranscriptSegment) -> str:
        """Render one transcript row.

        Args:
            segment: The segment.

        Returns:
            str: The table row.
        """
        end = f'<div class="end">{_EN_DASH}{_esc(segment.end)}</div>' if segment.end else ""
        cells = [f'<td class="time">{_esc(segment.start)}{end}</td>']
        if self.speakers:
            cells.append(f'<td class="speaker">{_esc(segment.speaker)}</td>')
        cells.append(f"<td>{_source_text(segment.text)}</td>")
        translation = segment.translation or ""
        if self.has_translation:
            cells.append(f"<td>{_source_text(translation)}</td>")
        keep = max(len(segment.text), len(translation)) <= _KEEP_TOGETHER_CHARS
        return f"<tr{' class="keep"' if keep else ''}>{''.join(cells)}</tr>"


# Emoji are left to fontconfig's fallback: naming the emoji font here would make
# Pango draw digits from it too. Tables use a fixed layout, since automatic
# layout measures every cell of a transcript of thousands of rows.
_STYLE = """
@page {
  size: A4;
  margin: 2.3cm 1.8cm 2cm;
  @top-left { content: element(name); }
  @top-right { content: element(case); }
  @bottom-left { content: element(disclaimer); }
  @bottom-right {
    content: "__PAGE__ " counter(page) " / " counter(pages);
    font: 8pt 'Noto Sans', 'DejaVu Sans', Arial, sans-serif; color: #666;
  }
}
/* The first page carries the file name in its title block. */
@page :first { @top-left { content: none; } }
* { box-sizing: border-box; }
body {
  margin: 0; color: #1c1c1c; font-size: 9.5pt; line-height: 1.45;
  font-family: 'Noto Sans', 'Noto Sans CJK SC', 'DejaVu Sans', Arial, sans-serif;
}
.run-name, .run-case, .run-disclaimer { font-size: 8pt; color: #666; white-space: nowrap; }
.run-name { position: running(name); }
.run-case { position: running(case); color: #1c1c1c; font-weight: 600; }
/* Not named "note": WeasyPrint 70 prints a running element of that name in the text as well. */
.run-disclaimer { position: running(disclaimer); }
header { border-bottom: 1.5pt solid #9b6b08; padding-bottom: 8pt; margin-bottom: 14pt; }
h1 { font-size: 21pt; font-weight: 600; line-height: 1.2; margin: 0; }
.file { font-size: 11pt; color: #555; margin: 3pt 0 0; overflow-wrap: break-word; }
h2 { font-size: 14pt; font-weight: 600; line-height: 1.25; margin: 0 0 7pt; break-after: avoid; }
h3 { font-size: 10.5pt; font-weight: 600; margin: 12pt 0 4pt; break-after: avoid; }
h3.front { margin-top: 14pt; bookmark-level: none; }
.no { color: #9b6b08; margin-right: 7pt; }
section { margin-top: 24pt; }
section.first, section.transcript { break-before: page; margin-top: 0; }
.basis { color: #666; font-size: 8.5pt; margin: 0 0 8pt; break-after: avoid; }
table { width: 100%; border-collapse: collapse; table-layout: fixed; }
td, th { text-align: left; vertical-align: top; overflow-wrap: break-word; }
.src { white-space: pre-line; }
[dir="rtl"] { direction: rtl; text-align: right; }
.mono { font-family: 'DejaVu Sans Mono', 'Liberation Mono', monospace; font-size: 7.5pt; }
/* Key data and analyses */
.facts th { width: 46mm; font-weight: 400; color: #666; }
.facts th, .facts td { padding: 2.5pt 6pt 2.5pt 0; border-bottom: .5pt solid #e4e4e4; }
.facts tr { break-inside: avoid; }
.facts .off td { color: #666; }
.facts .gap td { font-weight: 600; color: #8a1c1c; }
.facts .omitted { font-weight: 400; color: #666; }
/* Contents. Floated page numbers: a target-counter in a flex item prints 0. */
nav { break-inside: avoid; }
nav ul { list-style: none; margin: 0; padding: 0; }
nav li { padding: 2pt 0; border-bottom: .5pt solid #e4e4e4; }
nav a { color: #1c1c1c; text-decoration: none; }
nav a::after { content: target-counter(attr(href), page); float: right; color: #666; }
/* Summary */
.prose p { margin: 0 0 6pt; orphans: 3; widows: 3; }
.prose ul, .prose ol { margin: 0 0 6pt; padding-left: 14pt; }
.prose h1, .prose h2, .prose h3, .prose h4, .prose h5, .prose h6 {
  font-size: 10pt; font-weight: 600; margin: 8pt 0 3pt; bookmark-level: none;
}
/* Findings: the title bar is the table's head, so it never ends a page alone and
   repeats over a finding that continues on the next one. */
.finding { margin: 0 0 10pt; border: .5pt solid #d4d4d4; }
.finding thead td { background: #f4f2ed; padding: 4pt 7pt; }
.finding .no { font-weight: 600; }
.finding .label { width: 30mm; }
.finding tbody th { font-weight: 400; color: #666; font-size: 8.5pt; }
.finding tbody th, .finding tbody td { padding: 3.5pt 7pt; border-top: .5pt solid #e4e4e4; }
.finding img { max-width: 80mm; max-height: 60mm; }
.tag {
  font-size: 8.5pt; padding: 1pt 5pt; border-radius: 2pt; margin-right: 5pt;
  background: #fff; border: .5pt solid #d4d4d4;
}
.tag.high { background: #f6dede; border-color: #e3b9b9; color: #7a1717; }
.where { float: right; color: #444; }
/* Pictures */
.frames td { padding: 5pt 0; border-bottom: .5pt solid #e4e4e4; }
.frames tr { break-inside: avoid; }
.frames .pic { width: 68mm; padding-right: 6mm; }
.frames .pic img { display: block; max-width: 62mm; max-height: 62mm; }
.faces .pic { width: 38mm; }
.faces .pic img { max-width: 32mm; max-height: 38mm; }
.when { font-weight: 600; margin-bottom: 2pt; }
.meta { color: #666; }
.grid figure { display: inline-block; vertical-align: top; width: 41mm; margin: 0 2mm 5pt 0; break-inside: avoid; }
.grid img { display: block; max-width: 41mm; max-height: 41mm; }
.grid figcaption { font-size: 8pt; color: #666; margin-top: 1pt; }
/* Entities and words */
.entities th { font-size: 8.5pt; font-weight: 600; border-bottom: .75pt solid #1c1c1c; padding: 2pt 6pt 2pt 0; }
.entities td { padding: 3pt 6pt 3pt 0; border-bottom: .5pt solid #e4e4e4; }
.entities th:first-child { width: 46mm; }
.words-block { break-inside: avoid; }
.pair > tbody > tr > td { padding-right: 8mm; }
.pair > tbody > tr > td:last-child { padding-right: 0; }
.bars td { padding: 1.5pt 0; vertical-align: middle; line-height: 1.2; }
.bars .word { width: 32mm; padding-right: 3mm; }
.bars .track { border-left: .5pt solid #b5b5b5; }
.bars .bar { height: 6.5pt; background: #9b6b08; border-radius: 0 2pt 2pt 0; }
.bars .num { width: 11mm; text-align: right; color: #444; font-variant-numeric: tabular-nums; }
/* Transcript */
.transcript th { font-size: 8.5pt; font-weight: 600; border-bottom: .75pt solid #1c1c1c; padding: 2pt 8pt 3pt 0; }
.transcript td { padding: 4pt 8pt 4pt 0; border-bottom: .5pt solid #e4e4e4; }
.transcript .keep { break-inside: avoid; }
.transcript .time { width: 17mm; font-variant-numeric: tabular-nums; }
.transcript .speaker { width: 23mm; }
.transcript .end { color: #777; font-size: 8pt; }
"""
