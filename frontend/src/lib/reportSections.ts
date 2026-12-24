import type { JobResult, ReportSection } from '../api/types'
import type { Strings } from '../i18n'

/** The backend's limit on a report's title (`MAX_TITLE_LENGTH`). */
export const MAX_REPORT_TITLE = 200

/** What the report dialog calls each section. */
export const REPORT_SECTION_LABELS: Record<ReportSection, keyof Strings> = {
  summary: 'results.tab_summary',
  hate_speech: 'results.tab_hate_speech',
  visual_context: 'results.tab_visual_context',
  faces: 'results.tab_faces',
  words: 'report.section_words',
  transcript: 'results.tab_transcript',
}

/** Every section a report can have, in the order it prints them. */
export const ALL_REPORT_SECTIONS: ReportSection[] = [
  'summary',
  'hate_speech',
  'visual_context',
  'faces',
  'words',
  'transcript',
]

/**
 * The sections a job's report can fill, in the order it prints them.
 *
 * Mirrors `available_sections` in `nextext/api/report.py`, which has the last
 * word: it leaves out a section it has nothing for.
 *
 * @param result - The job's result.
 * @returns The sections; empty when there is nothing to report.
 */
export function reportSections(result: JobResult): ReportSection[] {
  const filled: [ReportSection, boolean][] = [
    ['summary', Boolean(result.summary?.trim())],
    ['hate_speech', Boolean(result.hate_speech_findings?.length)],
    ['visual_context', Boolean(result.frame_captions?.length || result.keyframes_url)],
    ['faces', Boolean(result.faces?.entries.length)],
    ['words', Boolean(result.word_counts?.length || result.named_entities?.length)],
    ['transcript', result.transcript.length > 0],
  ]
  return filled.filter(([, present]) => present).map(([section]) => section)
}
