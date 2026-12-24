import { useEffect, useId, useLayoutEffect, useRef, useState, type FormEvent } from 'react'
import { createPortal } from 'react-dom'
import { ActionBar, Banner, Button, Input, Spinner, usePurpose } from '@infra/ui'
import { PURPOSE_SCOPE } from '../../api/client'
import { describeError, type ErrorDescriptor } from '../../api/errorMessage'
import type { ReportRequest, ReportSection } from '../../api/types'
import { useT } from '../../i18n/LanguageContext'
import { MAX_REPORT_TITLE, REPORT_SECTION_LABELS } from '../../lib/reportSections'

interface ReportDialogProps {
  heading: string
  /** What the user should know about the choice, shown under the sections. */
  note?: string
  /** Shown while `onCreate` runs. */
  creatingLabel: string
  /** The sections to choose from, in print order. */
  sections: ReportSection[]
  /** Makes and saves what was chosen; aborted when the dialog is dismissed. */
  onCreate: (request: ReportRequest, signal: AbortSignal) => Promise<void>
  /** Called when `onCreate` is done or the user dismisses the dialog. */
  onClose: () => void
}

/**
 * What goes into a PDF report, or into the reports of all jobs: the title and
 * the sections.
 *
 * Mounted only while open. Every section on offer starts selected except
 * the faces, which are printed only when asked for. Long recordings take a
 * while to paginate, so the dialog stays open and busy until the PDF is there;
 * dismissing it before then drops the request.
 *
 * A native modal dialog, like the header's purpose dialog: that one opens on
 * top when the backend asks for a purpose, and the request then goes on.
 *
 * @param props - See {@link ReportDialogProps}.
 */
export function ReportDialog({ heading, note, creatingLabel, sections, onCreate, onClose }: ReportDialogProps) {
  const t = useT()
  const id = useId()
  const dialogRef = useRef<HTMLDialogElement>(null)
  const requestRef = useRef<AbortController | null>(null)
  const [title, setTitle] = useState(() => t('report.default_title'))
  const [chosen, setChosen] = useState<ReportSection[]>(() => sections.filter((section) => section !== 'faces'))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<ErrorDescriptor | null>(null)
  const caseRef = usePurpose(PURPOSE_SCOPE).purpose?.caseRef

  // Closing before the unmount is what hands the focus back to the button.
  useLayoutEffect(() => {
    const dialog = dialogRef.current
    if (dialog && !dialog.open) dialog.showModal()
    return () => dialog?.close()
  }, [])
  useEffect(() => () => requestRef.current?.abort(), [])

  function toggle(section: ReportSection) {
    setChosen((now) => (now.includes(section) ? now.filter((s) => s !== section) : [...now, section]))
  }

  async function create(event: FormEvent) {
    event.preventDefault()
    const controller = new AbortController()
    requestRef.current = controller
    setError(null)
    setBusy(true)
    try {
      const wanted = sections.filter((section) => chosen.includes(section))
      await onCreate({ title, sections: wanted }, controller.signal)
      if (!controller.signal.aborted) onClose()
    } catch (err) {
      if (!controller.signal.aborted) setError(describeError(err))
    } finally {
      setBusy(false)
    }
  }

  function dismiss() {
    requestRef.current?.abort()
    onClose()
  }

  return createPortal(
    <dialog
      ref={dialogRef}
      aria-labelledby={`${id}-heading`}
      onCancel={(event) => {
        event.preventDefault()
        dismiss()
      }}
      className="m-auto w-[calc(100%-2rem)] max-w-md rounded-lg border border-border bg-background p-0 text-foreground shadow-lg backdrop:bg-background/80"
    >
      <form noValidate onSubmit={(event) => void create(event)} className="flex flex-col gap-4 p-5">
        <h2 id={`${id}-heading`} className="text-base font-semibold">
          {heading}
        </h2>
        <div className="flex flex-col gap-1.5">
          <label htmlFor={`${id}-title`} className="text-sm font-medium">
            {t('report.title')}
          </label>
          <Input
            id={`${id}-title`}
            value={title}
            maxLength={MAX_REPORT_TITLE}
            disabled={busy}
            onChange={(event) => setTitle(event.target.value)}
          />
        </div>
        <fieldset disabled={busy} className="flex flex-col gap-2">
          <legend className="mb-1.5 text-sm font-medium">{t('report.sections')}</legend>
          {sections.map((section) => (
            <label key={section} className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                className="h-4 w-4 accent-primary"
                checked={chosen.includes(section)}
                onChange={() => toggle(section)}
              />
              {t(REPORT_SECTION_LABELS[section])}
            </label>
          ))}
        </fieldset>
        {note && <p className="text-sm text-muted-foreground">{note}</p>}
        <p className="text-sm text-muted-foreground">
          {caseRef ? t('report.case_ref', { ref: caseRef }) : t('report.no_case_ref')}
        </p>
        {error && <Banner variant="danger">{t(error.key, error.vars)}</Banner>}
        {busy && (
          <p className="flex items-center gap-2 text-sm text-muted-foreground">
            <Spinner label={creatingLabel} />
            <span aria-hidden>{creatingLabel}</span>
          </p>
        )}
        <ActionBar className="pt-1">
          <Button type="button" variant="secondary" size="sm" onClick={dismiss}>
            {t('common.cancel')}
          </Button>
          <Button type="submit" size="sm" disabled={busy || chosen.length === 0}>
            {t('report.submit')}
          </Button>
        </ActionBar>
      </form>
    </dialog>,
    document.body,
  )
}
