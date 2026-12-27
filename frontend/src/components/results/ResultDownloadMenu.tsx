import { useId, type KeyboardEvent, type ReactNode } from 'react'
import { ChevronDownIcon, DownloadButton, Menu, MenuItem } from '@infra/ui'
import { useT } from '../../i18n/LanguageContext'
import { useArtifactDownload } from '../../hooks/useArtifactDownload'
import type { DownloadGroup } from '../../lib/resultDownloads'

interface ResultDownloadMenuProps {
  jobId: string
  /** The upload's name without its extension, prefixing the archive's name. */
  stem: string
  /** The single results with their files, from `downloadGroups`. */
  groups: DownloadGroup[]
  /** Opens the report dialog; omitted when the job has nothing to report. */
  onReport?: () => void
}

/** One headed part of the menu. */
function Section({ heading, children }: { heading: string; children: ReactNode }) {
  const id = useId()
  return (
    <div role="group" aria-labelledby={id}>
      <div id={id} className="px-2.5 pb-1 pt-1.5 text-xs font-medium text-muted-foreground">
        {heading}
      </div>
      {children}
    </div>
  )
}

/** Moves the focus along a line of formats, which the menu itself only walks up and down. */
function moveAlongLine(event: KeyboardEvent<HTMLElement>) {
  const step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0
  if (step === 0) return
  event.preventDefault()
  const formats = [...event.currentTarget.querySelectorAll<HTMLElement>('[role="menuitem"]')]
  formats[formats.indexOf(document.activeElement as HTMLElement) + step]?.focus()
}

/**
 * Everything a job has to download, as one menu in the result panel's header.
 *
 * First what covers the whole job (the archive and the PDF report), then a line
 * per result with its formats side by side. The menu is the same on every tab,
 * so nothing has to be opened first to be downloaded. A busy state blocks a
 * second download, and a failure shows inline beside the trigger.
 *
 * @param jobId - The job whose artifacts to download.
 * @param stem - The upload's name without its extension.
 * @param groups - The single results with their files.
 * @param onReport - Opens the report dialog, if the job has anything to report.
 */
export function ResultDownloadMenu({ jobId, stem, groups, onReport }: ResultDownloadMenuProps) {
  const t = useT()
  const { busy, error, download } = useArtifactDownload(jobId)

  return (
    <div className="flex items-center gap-2">
      {error && <span className="text-sm text-danger">{t(error.key, error.vars)}</span>}
      <Menu
        align="end"
        // Wide enough for a line of four formats, and never past a phone's left edge.
        panelClassName="w-max max-w-[min(27rem,calc(100vw-4rem))]"
        trigger={(props) => (
          <DownloadButton
            {...props}
            label={t('downloads.menu')}
            disabled={busy !== null}
            busy={busy !== null}
            className="gap-1 px-2"
          >
            <ChevronDownIcon className="h-3.5 w-3.5" />
          </DownloadButton>
        )}
      >
        <Section heading={t('downloads.whole_job')}>
          <MenuItem onSelect={() => void download({ name: 'archive.zip', fileName: `${stem}_archive.zip` })}>
            {t('downloads.all_zip')}
          </MenuItem>
          {onReport && <MenuItem onSelect={onReport}>{t('downloads.report_pdf')}</MenuItem>}
        </Section>
        {groups.length > 0 && (
          <>
            <div role="separator" className="my-1 border-t border-border" />
            <Section heading={t('downloads.single_results')}>
              {groups.map((group) => (
                <div key={group.id} className="flex items-start gap-3 px-2.5 py-0.5" onKeyDown={moveAlongLine}>
                  {/* Hidden here because every format says it: "Transcript CSV". */}
                  <span aria-hidden className="w-32 shrink-0 py-1 text-foreground">
                    {group.label}
                  </span>
                  <div className="flex flex-wrap gap-1">
                    {group.items.map((item) => (
                      <MenuItem
                        key={item.name}
                        className="w-auto gap-0 border border-border px-2 py-1"
                        onSelect={() => void download(item)}
                      >
                        <span className="sr-only">{group.label} </span>
                        {item.label}
                      </MenuItem>
                    ))}
                  </div>
                </div>
              ))}
            </Section>
          </>
        )}
      </Menu>
    </div>
  )
}
