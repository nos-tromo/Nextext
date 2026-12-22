import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

vi.mock('../../lib/download', () => ({
  downloadBatchArtifact: vi.fn(),
  downloadBatchReports: vi.fn(async () => {}),
}))
vi.mock('../../hooks/useAppConfig', () => ({ useAppConfig: vi.fn() }))

import { downloadBatchArtifact, downloadBatchReports } from '../../lib/download'
import { useAppConfig } from '../../hooks/useAppConfig'
import { BatchDownloadMenu } from './BatchDownloadMenu'

const mockedDownload = vi.mocked(downloadBatchArtifact)
const mockedReports = vi.mocked(downloadBatchReports)

function setFacesMode(faces: 'off' | 'detect') {
  vi.mocked(useAppConfig).mockReturnValue({
    data: { language: 'en', require_purpose: [], faces },
  } as unknown as ReturnType<typeof useAppConfig>)
}

function openReportDialog() {
  render(<BatchDownloadMenu completedCount={2} />)
  fireEvent.click(screen.getByRole('button', { name: /Download all jobs/ }))
  fireEvent.click(screen.getByRole('menuitem', { name: 'PDF reports (ZIP)' }))
  return screen.getByRole('dialog', { name: 'Create PDF reports' })
}

describe('BatchDownloadMenu', () => {
  beforeEach(() => {
    mockedDownload.mockReset()
    mockedReports.mockReset().mockResolvedValue(undefined)
    setFacesMode('off')
  })
  afterEach(() => vi.restoreAllMocks())

  it('disables the trigger when no jobs have completed', () => {
    render(<BatchDownloadMenu completedCount={0} />)
    expect(screen.getByRole('button', { name: /Download all jobs/ })).toBeDisabled()
  })

  it('opens the menu with every option when jobs are available', () => {
    render(<BatchDownloadMenu completedCount={2} />)
    fireEvent.click(screen.getByRole('button', { name: /Download all jobs/ }))
    expect(screen.getAllByRole('menuitem').map((item) => item.textContent)).toEqual([
      'Combined JSONL (Document Intelligence)',
      'Full batch (ZIP)',
      'PDF reports (ZIP)',
    ])
  })

  it('downloads the combined JSONL when that option is chosen', async () => {
    render(<BatchDownloadMenu completedCount={2} />)
    fireEvent.click(screen.getByRole('button', { name: /Download all jobs/ }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'Combined JSONL (Document Intelligence)' }))
    await waitFor(() => expect(mockedDownload).toHaveBeenCalledWith('docint.jsonl', 'nextext_docint.jsonl'))
  })

  it('downloads the full ZIP batch when that option is chosen', async () => {
    render(<BatchDownloadMenu completedCount={2} />)
    fireEvent.click(screen.getByRole('button', { name: /Download all jobs/ }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'Full batch (ZIP)' }))
    await waitFor(() => expect(mockedDownload).toHaveBeenCalledWith('archive.zip', 'nextext_batch.zip'))
  })

  it('surfaces a generic localized inline error when the download fails', async () => {
    mockedDownload.mockRejectedValueOnce(new Error('no jobs to download'))
    render(<BatchDownloadMenu completedCount={1} />)
    fireEvent.click(screen.getByRole('button', { name: /Download all jobs/ }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'Combined JSONL (Document Intelligence)' }))
    await waitFor(() =>
      expect(
        screen.getByText('Something went wrong. Please try again or contact support.'),
      ).toBeInTheDocument(),
    )
  })

  it('asks for the title and sections once, then creates the reports of all jobs', async () => {
    const dialog = openReportDialog()
    expect(dialog).toHaveTextContent('apply to all finished jobs')
    expect(mockedReports).not.toHaveBeenCalled()

    fireEvent.change(screen.getByLabelText('Title'), { target: { value: 'Synthetic title' } })
    fireEvent.click(screen.getByLabelText('Transcript'))
    fireEvent.click(screen.getByRole('button', { name: 'Create' }))

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(mockedReports).toHaveBeenCalledExactlyOnceWith(
      { title: 'Synthetic title', sections: ['summary', 'hate_speech', 'visual_context', 'words'] },
      expect.any(AbortSignal),
    )
    expect(mockedDownload).not.toHaveBeenCalled()
  })

  it('leaves the faces out of the choice where the deployment has them off', () => {
    openReportDialog()
    expect(screen.getAllByRole('checkbox')).toHaveLength(5)
    expect(screen.queryByLabelText('Faces')).not.toBeInTheDocument()
  })

  it('offers the faces, deselected, where the deployment looks for them', () => {
    setFacesMode('detect')
    openReportDialog()
    expect(screen.getByLabelText('Faces')).not.toBeChecked()
  })
})
