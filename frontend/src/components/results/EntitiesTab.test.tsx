import { expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import { EntitiesTab } from './EntitiesTab'
import type { JobResult } from '../../api/types'

it('lets an entity follow its own script, but not its category', () => {
  const result = { named_entities: [{ entity: 'بلدية المدينة', category: 'Organisation', frequency: 2 }] }
  render(<EntitiesTab result={result as unknown as JobResult} />)
  expect(screen.getByText('بلدية المدينة')).toHaveAttribute('dir', 'auto')
  expect(screen.getByText('Organisation')).not.toHaveAttribute('dir')
})
