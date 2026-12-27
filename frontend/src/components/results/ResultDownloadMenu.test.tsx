import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

vi.mock('../../lib/download', () => ({
  downloadArtifact: vi.fn(),
}))

import { downloadArtifact } from '../../lib/download'
import { ResultDownloadMenu } from './ResultDownloadMenu'
import type { DownloadSpec } from './DownloadButtons'

const mockedDownload = vi.mocked(downloadArtifact)

const ITEMS: DownloadSpec[] = [
  { name: 'transcript.csv', label: 'CSV', fileName: 'clip_transcript.csv' },
  { name: 'transcript.xlsx', label: 'XLSX', fileName: 'clip_transcript.xlsx' },
]

describe('ResultDownloadMenu', () => {
  beforeEach(() => {
    mockedDownload.mockReset()
  })

  it('opens a menu with every format of the tab', () => {
    render(<ResultDownloadMenu jobId="j1" tabLabel="Transcript" items={ITEMS} />)
    fireEvent.click(screen.getByRole('button', { name: 'Download Transcript' }))
    expect(screen.getByRole('menuitem', { name: 'CSV' })).toBeInTheDocument()
    expect(screen.getByRole('menuitem', { name: 'XLSX' })).toBeInTheDocument()
  })

  it('downloads the chosen format', async () => {
    mockedDownload.mockResolvedValue(undefined)
    render(<ResultDownloadMenu jobId="j1" tabLabel="Transcript" items={ITEMS} />)
    fireEvent.click(screen.getByRole('button', { name: 'Download Transcript' }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'XLSX' }))
    await waitFor(() =>
      expect(mockedDownload).toHaveBeenCalledWith('j1', 'transcript.xlsx', 'clip_transcript.xlsx'),
    )
  })

  it('reports a failed download beside the trigger', async () => {
    mockedDownload.mockRejectedValue(new Error('boom'))
    const { container } = render(<ResultDownloadMenu jobId="j1" tabLabel="Transcript" items={ITEMS} />)
    fireEvent.click(screen.getByRole('button', { name: 'Download Transcript' }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'CSV' }))
    await waitFor(() => expect(container.querySelector('.text-danger')).not.toBeNull())
  })

  it('holds the trigger while a download runs', async () => {
    mockedDownload.mockReturnValue(new Promise(() => {}))
    render(<ResultDownloadMenu jobId="j1" tabLabel="Transcript" items={ITEMS} />)
    fireEvent.click(screen.getByRole('button', { name: 'Download Transcript' }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'CSV' }))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Download Transcript' })).toBeDisabled())
  })

  it('ends with the report, which asks for choices instead of downloading', () => {
    const onReport = vi.fn()
    render(<ResultDownloadMenu jobId="j1" tabLabel="Transcript" items={ITEMS} onReport={onReport} />)
    fireEvent.click(screen.getByRole('button', { name: 'Download Transcript' }))
    expect(screen.getAllByRole('menuitem').map((m) => m.textContent)).toEqual(['CSV', 'XLSX', 'PDF report'])
    expect(screen.getByRole('separator')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('menuitem', { name: 'PDF report' }))
    expect(onReport).toHaveBeenCalledOnce()
    expect(mockedDownload).not.toHaveBeenCalled()
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
  })

  it('offers the report alone for a tab without downloads, and is named after it', () => {
    render(<ResultDownloadMenu jobId="j1" tabLabel="Faces" items={[]} onReport={() => {}} />)
    fireEvent.click(screen.getByRole('button', { name: 'Create PDF report' }))
    expect(screen.getAllByRole('menuitem').map((m) => m.textContent)).toEqual(['PDF report'])
    expect(screen.queryByRole('separator')).not.toBeInTheDocument()
  })

  it('renders nothing for a tab without downloads or report', () => {
    const { container } = render(<ResultDownloadMenu jobId="j1" tabLabel="Transcript" items={[]} />)
    expect(container.firstChild).toBeNull()
  })
})
