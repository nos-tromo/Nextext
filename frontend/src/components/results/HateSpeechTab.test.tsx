import { describe, expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { HateSpeechTab } from './HateSpeechTab'
import type { HateSpeechFinding, JobResult, TranscriptSegment } from '../../api/types'

function segment(text: string): TranscriptSegment {
  return {
    start: '0:00:01',
    end: '0:00:02',
    start_seconds: 1,
    end_seconds: 2,
    speaker: null,
    text,
    translation: null,
  }
}

function finding(overrides: Partial<HateSpeechFinding> = {}): HateSpeechFinding {
  return {
    hate_speech: true,
    category: 'ethnicity',
    confidence: 'high',
    reason: 'Calls for expelling a group.',
    text: 'Genau, raus mit denen.',
    start: '0:00:04',
    speaker: null,
    translation: null,
    ...overrides,
  }
}

function makeResult(overrides: Partial<JobResult> = {}): JobResult {
  return {
    transcript: [segment('Im Bus rief jemand etwas.'), segment('Genau, raus mit denen.'), segment('Weiter.')],
    transcript_language: 'de',
    resolved_src_lang: 'de',
    summary: null,
    word_counts: null,
    named_entities: null,
    wordcloud_url: null,
    keyframes_url: null,
    media_url: null,
    frame_captions: null,
    hate_speech_findings: [finding()],
    faces: null,
    skipped: false,
    skip_reason: null,
    skip_reason_code: null,
    task: 'transcribe',
    ...overrides,
  }
}

describe('HateSpeechTab', () => {
  it('counts flagged segments against the whole transcript, not against the findings', () => {
    render(<HateSpeechTab result={makeResult()} />)
    expect(screen.getByText('1 of 3 segments flagged.')).toBeInTheDocument()
  })

  it('shows who said it and the translation aid next to the original wording', () => {
    const result = makeResult({
      hate_speech_findings: [finding({ speaker: 'Speaker 2', translation: 'Exactly, get them out.' })],
    })
    render(<HateSpeechTab result={result} />)
    expect(screen.getByText('Speaker 2')).toBeInTheDocument()
    expect(screen.getByText('Genau, raus mit denen.')).toBeInTheDocument()
    expect(screen.getByText('Exactly, get them out.').closest('p')).toHaveTextContent('Translation: Exactly, get them out.')
  })

  it('renders no speaker or translation line for an undiarized, untranslated job', () => {
    render(<HateSpeechTab result={makeResult()} />)
    expect(screen.queryByText(/^Speaker/)).not.toBeInTheDocument()
    expect(screen.queryByText(/^Translation:/)).not.toBeInTheDocument()
  })

  it('counts frame findings on their own and marks them as video frames', () => {
    const result = makeResult({
      hate_speech_findings: [
        finding({ source: 'transcript' }),
        finding({ source: 'frame', text: 'A flag bearing a hate symbol.', start: '0:00:03' }),
      ],
    })
    render(<HateSpeechTab result={result} />)
    expect(screen.getByText('1 of 3 segments flagged.')).toBeInTheDocument()
    expect(screen.getByText('1 video frame flagged.')).toBeInTheDocument()
    expect(screen.getAllByText('Video frame')).toHaveLength(1)
  })

  it('reports only the frames for a silent clip', () => {
    const result = makeResult({
      transcript: [],
      skipped: true,
      hate_speech_findings: [finding({ source: 'frame', text: 'A flag bearing a hate symbol.' })],
    })
    render(<HateSpeechTab result={result} />)
    expect(screen.queryByText(/segments? flagged/)).not.toBeInTheDocument()
    expect(screen.getByText('1 video frame flagged.')).toBeInTheDocument()
  })

  it('keeps the empty state when nothing was flagged', () => {
    render(<HateSpeechTab result={makeResult({ hate_speech_findings: [] })} />)
    expect(screen.getByText('No hate-speech findings for this job.')).toBeInTheDocument()
  })

  it('lets the finding, its translation and the reason follow their own script', () => {
    const texts = { text: 'ليخرجوا جميعا!', translation: 'Alle sollen gehen!', reason: 'دعوة إلى طرد مجموعة.' }
    render(<HateSpeechTab result={makeResult({ hate_speech_findings: [finding(texts)] })} />)
    for (const text of [texts.text, texts.reason]) expect(screen.getByText(text)).toHaveAttribute('dir', 'auto')
    // Behind its label: isolated, so its script cannot move the label.
    expect(screen.getByText(texts.translation).tagName).toBe('BDI')
  })
})
