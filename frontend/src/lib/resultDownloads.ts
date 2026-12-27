import type { JobResult } from '../api/types'
import type { useT } from '../i18n/LanguageContext'
import { transcriptHasTranslation } from './transcriptTable'

/** The result panel's tabs. */
export type ResultTabId =
  | 'transcript'
  | 'visual_context'
  | 'faces'
  | 'summary'
  | 'words'
  | 'wordcloud'
  | 'entities'
  | 'hate_speech'

/** One file a job offers. */
export interface DownloadSpec {
  /** Artifact name on the backend, e.g. `transcript.csv`. */
  name: string
  /** What the menu shows, e.g. `CSV`. */
  label: string
  /** Suggested download file name shown to the browser, e.g. `clip_transcript.csv`. */
  fileName: string
}

/** One result and its files: a line of the download menu. */
export interface DownloadGroup {
  id: ResultTabId | 'translation'
  label: string
  items: DownloadSpec[]
}

type Translate = ReturnType<typeof useT>

/** A tab's CSV and XLSX pair, which most tables offer. */
function table(artifact: string, stem: string): DownloadSpec[] {
  return [
    { name: `${artifact}.csv`, label: 'CSV', fileName: `${stem}_${artifact}.csv` },
    { name: `${artifact}.xlsx`, label: 'XLSX', fileName: `${stem}_${artifact}.xlsx` },
  ]
}

/**
 * The files of one result tab, in the order the download menu shows them.
 *
 * @param tab - The tab.
 * @param result - The job's result.
 * @param stem - The upload's name without its extension, prefixing every file.
 * @param t - The translator, for the labels that are words rather than formats.
 * @returns The tab's downloads; empty for a tab without any.
 */
export function downloadsFor(tab: ResultTabId, result: JobResult, stem: string, t: Translate): DownloadSpec[] {
  const keyframes: DownloadSpec[] = result.keyframes_url
    ? [
        {
          name: 'keyframes.zip',
          label: t('downloads.keyframes_zip'),
          fileName: `${stem}_keyframes.zip`,
        },
      ]
    : []
  switch (tab) {
    case 'transcript':
      // Nothing to export from an empty transcript; the backend has no such files.
      if (result.transcript.length === 0) return []
      return [
        ...table('transcript', stem),
        { name: 'transcript.txt', label: 'TXT', fileName: `${stem}_transcript.txt` },
        { name: 'docint.jsonl', label: 'JSONL', fileName: `${stem}_docint.jsonl` },
      ]
    case 'visual_context':
      return [
        ...((result.frame_captions ?? []).length > 0
          ? [{ name: 'visual_context.txt', label: 'TXT', fileName: `${stem}_visual_context.txt` }]
          : []),
        ...keyframes,
      ]
    case 'faces':
      // The backend has no faces.zip or faces.csv without a face to put in them.
      if (!result.faces || result.faces.entries.length === 0) return []
      // The pictures and the detections table are two things, so each label says which.
      return [
        { name: 'faces.zip', label: t('downloads.faces_zip'), fileName: `${stem}_faces.zip` },
        { name: 'faces.csv', label: t('downloads.faces_csv'), fileName: `${stem}_faces.csv` },
      ]
    case 'summary':
      return [{ name: 'summary.txt', label: 'TXT', fileName: `${stem}_summary.txt` }]
    case 'words':
      return table('wordcounts', stem)
    case 'wordcloud':
      return [{ name: 'wordcloud.png', label: 'PNG', fileName: `${stem}_wordcloud.png` }]
    case 'entities':
      return table('entities', stem)
    case 'hate_speech':
      return table('hate_speech', stem)
  }
}

/**
 * Every result with files to download, in the order of the tabs.
 *
 * The translation has no tab of its own but a file of its own, so it follows
 * the transcript as its own line.
 *
 * @param tabs - The result's tabs.
 * @param result - The job's result.
 * @param stem - The upload's name without its extension, prefixing every file.
 * @param t - The translator.
 * @returns One group per result; results without files are left out.
 */
export function downloadGroups(
  tabs: { id: ResultTabId; label: string }[],
  result: JobResult,
  stem: string,
  t: Translate,
): DownloadGroup[] {
  const groups = tabs.flatMap<DownloadGroup>(({ id, label }) => {
    const own: DownloadGroup = { id, label, items: downloadsFor(id, result, stem, t) }
    if (id !== 'transcript' || !transcriptHasTranslation(result.transcript)) return [own]
    const file = { name: 'translation.txt', label: 'TXT', fileName: `${stem}_translation.txt` }
    return [own, { id: 'translation', label: t('results.col_translation'), items: [file] }]
  })
  return groups.filter((group) => group.items.length > 0)
}
