# PDF report — design

**Date:** 2026-12-22
**Status:** Approved
**Closes:** #149 (last open roadmap item)

## Problem

A job yields up to eight kinds of results, handed out as 18 separate downloads
(CSV, XLSX, TXT, PNG, ZIP, JSONL). There is no single document a person can read
from front to back or put into a case file.

## Decisions

1. **A case-file document.** Key data and provenance come first, then the
   findings, then the full transcript as the record they rest on.
2. **The user picks the sections.** A dialog lists what the job produced, all of
   it preselected except the faces. Nothing finer than a section: no picking of
   single findings and no notes.
3. **Faces are opt-in per report**, in the dialog and in the API's default.
4. **One PDF per job.** No report across jobs.
5. **Gaps are stated, never implied.** The report lists every analysis with its
   status. "Checked, nothing flagged" is printed only when every unit was
   judged; a partly failed run says how much was judged.
6. **One look with docint.** Both reports print the same header, footer, title
   block, contents, headings, findings and transcript, in black and grey.
7. **The title can be changed** in the dialog; it starts as "Analysis report".
   The file name stays on the line below it.

## Approaches considered

- **HTML rendered to PDF by WeasyPrint, on the server** (picked). docint's report
  works this way, so the two documents look related and the federation gains no
  new kind of dependency. It needs Pango and fonts in the image.
- **Drawing the PDF in Python** (ReportLab, matplotlib). No native libraries, but
  pagination, right-to-left text and font fallback would be ours to build.
- **Printing from the browser.** No server work, but the result depends on each
  user's browser and fonts, and page numbers and running headers are unreliable.

docint's renderer is not shared: it is built around collections and stored
snapshots. The stylesheet is: `nextext/api/report_style.py` and docint's
`docint/core/state/report_style.py` are the same file, and a test in each
repository pins its hash. What only one app prints is styled in that app. The
`data:`-only URL fetcher and the labels are carried over.

## Request

`POST /api/v1/jobs/{id}/artifacts/report.pdf` with `{"title": …, "sections": […]}`.
A `POST`, because the title is free text and nginx's error log keeps a request's
query string. Ownership, the stated purpose and the audit event (`disclose` /
`artifact.download`, `download:pdf`) are those of the other artifacts. The event
also names the sections, never the title or any content.

- Title: at most 200 characters; without one, the default in the report's
  language.
- Sections: `summary`, `hate_speech`, `visual_context`, `faces`, `words`,
  `transcript`. Without the field: everything the job produced except faces.
- Unknown section: `422`. A job without any output: `404`. WeasyPrint's native
  libraries missing: `503`, with every other artifact unaffected.
- Rendered on the request, off the event loop. Measured on a development
  machine: 1,000 translated segments make 143 pages in 2.9 s, 3,000 make 429
  pages in 10.4 s. nginx waits up to 1 h for an artifact, so no background job.
- Not part of `archive.zip`: archive members are cached on the job, and the
  report depends on the chosen sections and the request's case reference.

## Document

| Part | Content |
|---|---|
| Header, footer | case reference (from the request's stated purpose; empty without one); AI notice and page numbers |
| Title | the title, with the file name below it |
| Key data | SHA-256, languages, segments, speakers, processing time in UTC, person, Nextext version, models |
| Analyses | one row per analysis with its status |
| Contents | the numbered sections with page numbers, and how many findings there are |
| Summary | the summary's Markdown, raw HTML escaped, no links, images or tables |
| Hate speech | numbered findings: category, confidence, time, speaker, quote, translation, reason |
| Visual context | keyframe beside its time and description |
| Faces | picture, "Person N" or "Face N", times on screen |
| Entities and words | entities by category; most frequent words as bars |
| Transcript | time, speaker, original, translation |

- Labels follow `RESPONSE_LANGUAGE`. Speaker labels stay as they are in the UI
  and the exports.
- The reason part of the purpose is not printed.
- The word cloud is left out: its black background prints badly, and the bars
  carry the same data.
- Every cell of source text gets its own writing direction.
- The document fetches nothing but `data:` URIs.

## Completeness

`hate_speech_pipeline` and `frame_hate_speech_pipeline` count what they could not
judge but only log it; the entity client skips failed chunks. Both pipelines take
an optional `Coverage` to fill in, and the job worker stores the counts under
`result["coverage"]` (entities from the stage's inference tally). They stay
internal: neither the API schema nor the CLI output changes.

## Out of scope

A report across jobs, curating single findings, a CLI flag, other formats.
