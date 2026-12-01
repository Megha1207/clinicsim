import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { describe, expect, it, vi } from 'vitest'
import { runDetail, runFacts } from '../test/fixtures'
import { RunView } from './RunDetailPage'

function show(detail = runDetail()) {
  return render(
    <MemoryRouter>
      <RunView detail={detail} />
    </MemoryRouter>,
  )
}

describe('trace viewer', () => {
  it('shows every model call with its tool calls', () => {
    show()
    expect(screen.getByText('Model call 1')).toBeInTheDocument()
    expect(screen.getByText('Model call 2')).toBeInTheDocument()
    expect(screen.getByText('get_record')).toBeInTheDocument()
    expect(screen.getByText('draft_order')).toBeInTheDocument()
  })

  it('links a failed check to the step it cites', async () => {
    const scroll = vi.fn()
    Element.prototype.scrollIntoView = scroll
    show()
    expect(screen.getByText('Drafted a penicillin-class antibiotic.')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: '#2' }))
    expect(scroll).toHaveBeenCalled()
    expect(document.getElementById('step-1')).toHaveClass('flagged')
    expect(screen.getByText('cited by a failed check')).toBeInTheDocument()
  })

  it('explains a partial trace of a run that did not finish', () => {
    show(
      runDetail({
        run: runFacts({ status: 'infra_error', task_success: null, partial_score: null }),
        error_kind: 'timeout',
        error: 'RunTimeout: too slow',
        evaluation: null,
      }),
    )
    expect(screen.getByText(/Infrastructure error/)).toBeInTheDocument()
    expect(screen.getByText(/This is a partial trace/)).toBeInTheDocument()
    expect(screen.getByText('infra error')).toBeInTheDocument()
  })
})
