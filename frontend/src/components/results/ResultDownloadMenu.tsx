import { ChevronDownIcon, DownloadButton, Menu, MenuItem } from '@infra/ui'
import { useT } from '../../i18n/LanguageContext'
import { useArtifactDownload } from '../../hooks/useArtifactDownload'
import type { DownloadSpec } from './DownloadButtons'

interface ResultDownloadMenuProps {
  jobId: string
  /** The active tab's name, which the trigger says it downloads. */
  tabLabel: string
  /** The tab's downloads, from `downloadsFor`. */
  items: DownloadSpec[]
  /** Opens the report dialog; omitted when the job has nothing to report. */
  onReport?: () => void
}

/**
 * The active result tab's downloads, as one menu in the result panel's header.
 *
 * One quiet trigger instead of a row of format buttons, so the header keeps to
 * one line beside the tabs; the formats are the menu's items. Built like
 * `BatchDownloadMenu`: a busy state blocks a second download, and a failure
 * shows inline beside the trigger. The PDF report closes the menu on every tab,
 * set apart because it covers the whole job. Renders nothing for a tab without
 * downloads when there is no report either.
 *
 * @param jobId - The job whose artifacts to download.
 * @param tabLabel - The active tab's name.
 * @param items - The tab's downloads.
 * @param onReport - Opens the report dialog, if the job has anything to report.
 */
export function ResultDownloadMenu({ jobId, tabLabel, items, onReport }: ResultDownloadMenuProps) {
  const t = useT()
  const { busy, error, download } = useArtifactDownload(jobId)

  if (items.length === 0 && !onReport) return null

  return (
    <div className="flex items-center gap-2">
      {error && <span className="text-sm text-danger">{t(error.key, error.vars)}</span>}
      <Menu
        align="end"
        trigger={(props) => (
          <DownloadButton
            {...props}
            label={items.length > 0 ? t('results.download_tab', { tab: tabLabel }) : t('report.create')}
            disabled={busy !== null}
            busy={busy !== null}
            className="gap-1 px-2"
          >
            <ChevronDownIcon className="h-3.5 w-3.5" />
          </DownloadButton>
        )}
      >
        {items.map((item) => (
          <MenuItem key={item.name} onSelect={() => void download(item)}>
            {item.label}
          </MenuItem>
        ))}
        {onReport && items.length > 0 && <div role="separator" className="my-1 border-t border-border" />}
        {onReport && <MenuItem onSelect={onReport}>{t('downloads.report_pdf')}</MenuItem>}
      </Menu>
    </div>
  )
}
