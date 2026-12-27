import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'

vi.mock('../../lib/download', () => ({
  downloadArtifact: vi.fn(),
}))

import { downloadArtifact } from '../../lib/download'
import { ResultDownloadMenu } from './ResultDownloadMenu'
import type { DownloadGroup } from '../../lib/resultDownloads'

const mockedDownload = vi.mocked(downloadArtifact)

const GROUPS: DownloadGroup[] = [
  {
    id: 'transcript',
    label: 'Transcript',
    items: [
      { name: 'transcript.csv', label: 'CSV', fileName: 'clip_transcript.csv' },
      { name: 'transcript.xlsx', label: 'XLSX', fileName: 'clip_transcript.xlsx' },
    ],
  },
  { id: 'summary', label: 'Summary', items: [{ name: 'summary.txt', label: 'TXT', fileName: 'clip_summary.txt' }] },
]

const mount = (props: Partial<Parameters<typeof ResultDownloadMenu>[0]> = {}) =>
  render(<ResultDownloadMenu jobId="j1" stem="clip" groups={GROUPS} onReport={() => {}} {...props} />)
const trigger = () => screen.getByRole('button', { name: 'Download results' })
const item = (name: string) => screen.getByRole('menuitem', { name })
const names = (root: HTMLElement) => within(root).getAllByRole('menuitem').map((m) => m.textContent)

describe('ResultDownloadMenu', () => {
  beforeEach(() => {
    mockedDownload.mockReset()
    mockedDownload.mockResolvedValue(undefined)
  })

  it('puts the whole job first, then each result with its formats', () => {
    mount()
    fireEvent.click(trigger())
    expect(names(screen.getByRole('group', { name: 'Whole job' }))).toEqual(['All results (ZIP)', 'PDF report'])
    expect(names(screen.getByRole('group', { name: 'Single results' }))).toEqual([
      'Transcript CSV',
      'Transcript XLSX',
      'Summary TXT',
    ])
  })

  it.each([
    ['All results (ZIP)', 'archive.zip', 'clip_archive.zip'],
    ['Transcript XLSX', 'transcript.xlsx', 'clip_transcript.xlsx'],
  ])('downloads %s', async (label, artifact, fileName) => {
    mount()
    fireEvent.click(trigger())
    fireEvent.click(item(label))
    await waitFor(() => expect(mockedDownload).toHaveBeenCalledExactlyOnceWith('j1', artifact, fileName))
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
  })

  it('asks for choices instead of downloading the report', () => {
    const onReport = vi.fn()
    mount({ onReport })
    fireEvent.click(trigger())
    fireEvent.click(item('PDF report'))
    expect(onReport).toHaveBeenCalledOnce()
    expect(mockedDownload).not.toHaveBeenCalled()
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
  })

  it('leaves out the report and the single results a job does not have', () => {
    mount({ groups: [], onReport: undefined })
    fireEvent.click(trigger())
    expect(names(screen.getByRole('menu'))).toEqual(['All results (ZIP)'])
    expect(screen.queryByRole('group', { name: 'Single results' })).not.toBeInTheDocument()
    expect(screen.queryByRole('separator')).not.toBeInTheDocument()
  })

  it('moves between the formats of one result with the left and right arrows', () => {
    mount()
    fireEvent.click(trigger())
    item('Transcript CSV').focus()
    fireEvent.keyDown(item('Transcript CSV'), { key: 'ArrowRight' })
    expect(item('Transcript XLSX')).toHaveFocus()
    // Stops at the end of the line, as the up and down arrows do at the menu's.
    fireEvent.keyDown(item('Transcript XLSX'), { key: 'ArrowRight' })
    expect(item('Transcript XLSX')).toHaveFocus()
    fireEvent.keyDown(item('Transcript XLSX'), { key: 'ArrowLeft' })
    expect(item('Transcript CSV')).toHaveFocus()
    fireEvent.keyDown(item('Transcript CSV'), { key: 'ArrowDown' })
    expect(item('Transcript XLSX')).toHaveFocus()
  })

  it('reports a failed download beside the trigger', async () => {
    mockedDownload.mockRejectedValue(new Error('boom'))
    const { container } = mount()
    fireEvent.click(trigger())
    fireEvent.click(item('Transcript CSV'))
    await waitFor(() => expect(container.querySelector('.text-danger')).not.toBeNull())
  })

  it('holds the trigger while a download runs', async () => {
    mockedDownload.mockReturnValue(new Promise(() => {}))
    mount()
    fireEvent.click(trigger())
    fireEvent.click(item('Transcript CSV'))
    await waitFor(() => expect(trigger()).toBeDisabled())
  })
})
