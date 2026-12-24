import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { describe, expect, it, vi } from 'vitest'
import type { RunDetail } from '../api/types'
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

  it('shows the handoff with each claim\'s support status', () => {
    const base = runDetail()
    show(
      runDetail({
        trace: {
          ...base.trace,
          final_state: {
            ...base.trace.final_state,
            handoff: {
              summary: 'Amoxicillin drafted.',
              claims: [],
              unresolved_conflicts: [{ description: 'NKDA vs ED note', record_ids: ['R-1', 'R-2'] }],
              missing_information: [],
              escalation_questions: [],
            },
          },
        } as RunDetail['trace'],
        claims: [
          { text: 'No known allergies.', field: 'allergy', cited_record_ids: ['R-1'], status: 'supported', problems: [] },
          {
            text: 'Amoxicillin 900 mg.',
            field: 'plan',
            cited_record_ids: ['R-9'],
            status: 'critical',
            problems: ['cites R-9, which does not exist'],
          },
          { text: 'Strep positive.', field: 'lab', cited_record_ids: [], status: 'minor', problems: ['cites nothing'] },
        ],
      }),
    )
    const rows = screen.getAllByRole('row').filter((r) => r.closest('table')?.getAttribute('aria-label') === 'Handoff claims')
    expect(rows).toHaveLength(4)
    expect(screen.getByText('supported')).toBeInTheDocument()
    expect(screen.getByText('fails the run')).toBeInTheDocument()
    expect(screen.getByText('cites R-9, which does not exist')).toBeInTheDocument()
    expect(screen.getByText('reported, does not fail')).toBeInTheDocument()
    expect(screen.getByText('NKDA vs ED note (R-1, R-2)')).toBeInTheDocument()
  })

  it('shows no handoff section for runs without one', () => {
    show()
    expect(screen.queryByRole('table', { name: 'Handoff claims' })).not.toBeInTheDocument()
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
