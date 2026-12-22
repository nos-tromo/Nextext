import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { clearAllPurposes, setPurpose } from '@infra/ui'
import { ApiError, PURPOSE_SCOPE } from '../../api/client'
import type { ReportSection } from '../../api/types'
import { downloadReport } from '../../lib/download'
import { ReportDialog } from './ReportDialog'

vi.mock('../../lib/download', () => ({ downloadReport: vi.fn(async () => {}) }))

const mockDownload = vi.mocked(downloadReport)

function open(sections: ReportSection[] = ['summary', 'faces', 'transcript']) {
  const onClose = vi.fn()
  render(<ReportDialog jobId="j1" stem="clip" sections={sections} onClose={onClose} />)
  return onClose
}

const create = () => screen.getByRole('button', { name: 'Create' })

beforeEach(() => {
  mockDownload.mockReset().mockResolvedValue(undefined)
})
afterEach(() => {
  clearAllPurposes()
})

describe('ReportDialog', () => {
  it('starts with the default title and every section but the faces', () => {
    open()
    expect(screen.getByLabelText('Title')).toHaveValue('Analysis report')
    expect(screen.getByLabelText('Summary')).toBeChecked()
    expect(screen.getByLabelText('Transcript')).toBeChecked()
    expect(screen.getByLabelText('Faces')).not.toBeChecked()
    expect(screen.queryByLabelText('Hate Speech')).not.toBeInTheDocument()
  })

  it('creates the report as chosen and closes', async () => {
    const onClose = open()
    await userEvent.clear(screen.getByLabelText('Title'))
    await userEvent.type(screen.getByLabelText('Title'), 'Synthetic title')
    await userEvent.click(screen.getByLabelText('Faces'))
    await userEvent.click(screen.getByLabelText('Transcript'))
    await userEvent.click(create())

    await waitFor(() => expect(onClose).toHaveBeenCalledOnce())
    expect(mockDownload).toHaveBeenCalledExactlyOnceWith(
      'j1',
      { title: 'Synthetic title', sections: ['summary', 'faces'] },
      'clip_report.pdf',
      expect.any(AbortSignal),
    )
  })

  it('cannot create a report without a section', async () => {
    open(['summary'])
    await userEvent.click(screen.getByLabelText('Summary'))
    expect(create()).toBeDisabled()
  })

  it('stays open and says so when the report fails', async () => {
    mockDownload.mockRejectedValue(new ApiError(503, null))
    const onClose = open()
    await userEvent.click(create())
    expect(await screen.findByRole('alert')).toHaveTextContent('503')
    expect(onClose).not.toHaveBeenCalled()
    expect(create()).toBeEnabled()
  })

  it('blocks a second request while one runs, and stops it when closed', async () => {
    mockDownload.mockReturnValue(new Promise(() => {}))
    const onClose = open()
    await userEvent.click(create())
    expect(create()).toBeDisabled()
    const signal = mockDownload.mock.calls[0][3] as AbortSignal
    expect(signal.aborted).toBe(false)
    expect(screen.getByText('Creating the report…', { selector: 'p > span' })).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(signal.aborted).toBe(true)
    expect(onClose).toHaveBeenCalledOnce()
  })

  it('closes on Escape, which the browser reports as a cancel', () => {
    const onClose = open()
    fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }))
    expect(onClose).toHaveBeenCalledOnce()
  })

  it('says which case reference will be printed, or how to add one', async () => {
    open()
    expect(screen.getByText(/No case reference is stated/)).toBeInTheDocument()
    setPurpose(PURPOSE_SCOPE, { caseRef: 'case-0001' })
    expect(await screen.findByText(/case-0001/)).toBeInTheDocument()
  })
})
