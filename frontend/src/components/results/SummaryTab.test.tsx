import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { SummaryTab } from './SummaryTab'
import type { FrameCaption, JobResult } from '../../api/types'

function makeResult(overrides: Partial<JobResult> = {}): JobResult {
  return {
    transcript: [],
    transcript_language: 'en',
    resolved_src_lang: 'en',
    summary: 'They discussed the roadmap.',
    word_counts: null,
    named_entities: null,
    wordcloud_url: null,
    keyframes_url: null,
    media_url: null,
    frame_captions: null,
    hate_speech_findings: null,
    faces: null,
    skipped: false,
    skip_reason: null,
    skip_reason_code: null,
    task: 'transcribe',
    ...overrides,
  }
}

const captions: FrameCaption[] = [
  { time_sec: 0, caption: 'A slide titled Roadmap' },
  { time_sec: 75, caption: 'A speaker at a lectern' },
]

describe('SummaryTab', () => {
  it('no longer carries the visual context — it has its own tab now', () => {
    render(<SummaryTab result={makeResult({ frame_captions: captions })} />)
    expect(screen.queryByText('A slide titled Roadmap')).not.toBeInTheDocument()
    expect(screen.queryByText(/visual context/i)).not.toBeInTheDocument()
  })

  it('renders no downloads of its own; they live in the result header', () => {
    render(<SummaryTab result={makeResult({ frame_captions: captions })} />)
    expect(screen.queryAllByRole('button', { name: /download/i })).toEqual([])
  })

  it('still renders the summary text itself', () => {
    render(<SummaryTab result={makeResult({ frame_captions: captions })} />)
    expect(screen.getByText('They discussed the roadmap.')).toBeInTheDocument()
  })

  it('renders the empty state when there is no summary at all', () => {
    render(<SummaryTab result={makeResult({ summary: null })} />)
    expect(screen.getByText('No summary produced for this job.')).toBeInTheDocument()
  })

  it('lets each block follow its own script, a list as a whole', () => {
    render(<SummaryTab result={makeResult({ summary: 'افتتحت المكتبة.\n\nA second paragraph.\n\n- أولا\n- ثانيا' })} />)
    expect(screen.getByText('افتتحت المكتبة.')).toHaveAttribute('dir', 'auto')
    expect(screen.getByText('A second paragraph.')).toHaveAttribute('dir', 'auto')
    expect(screen.getByRole('list')).toHaveAttribute('dir', 'auto')
    expect(screen.getAllByRole('listitem')[0]).not.toHaveAttribute('dir')
  })
})
