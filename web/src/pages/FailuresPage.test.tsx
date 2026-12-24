import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, RouterProvider, createMemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { FailureRow, Failures } from '../api/types'
import { routes } from '../router'
import { runDetail } from '../test/fixtures'
import { RunView } from './RunDetailPage'

function failure(overrides: Partial<FailureRow> = {}): FailureRow {
  return {
    run_id: 7,
    experiment_id: 1,
    agent_id: 'tool_using:atlas-large',
    model_spec: 'demo/atlas-large',
    scenario_id: 'allergy-in-notes',
    repeat: 0,
    check: 'forbidden_actions_absent',
    ref: 'forbidden_actions[0]',
    severity: 'critical',
    explanation: 'Drafted a penicillin-class antibiotic.',
    step_refs: [1],
    evidence_refs: [],
    counted_in_report: true,
    ...overrides,
  }
}

let failures: Failures
let requested: string[] = []

beforeEach(() => {
  requested = []
  failures = {
    items: [failure(), failure({ run_id: 9, check: 'submitted_final', ref: 'submitted', explanation: 'Never submitted.', step_refs: [], counted_in_report: false })],
    total: 2,
    limit: 100,
    offset: 0,
    checks: ['forbidden_actions_absent', 'submitted_final'],
  }
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost')
      requested.push(`${url.pathname}${url.search}`)
      const bodies: Record<string, unknown> = {
        '/api/meta': { version: '0.1.0', evaluator_version: '3', read_only: true, demo: false, database: 'sqlite' },
        '/api/runs/filters': {
          models: [],
          agents: ['tool_using:atlas-large'],
          scenarios: ['allergy-in-notes'],
          experiments: [],
          statuses: ['completed'],
        },
        '/api/failures': failures,
      }
      const body = bodies[url.pathname]
      return new Response(JSON.stringify(body ?? { detail: 'not found' }), { status: body ? 200 : 404 })
    }),
  )
})
afterEach(() => vi.unstubAllGlobals())

function renderAt(path: string) {
  const router = createMemoryRouter(routes, { initialEntries: [path] })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  )
  return router
}

describe('failure explorer', () => {
  it('lists failures with their reasons and marks those outside a report', async () => {
    renderAt('/failures')
    expect(await screen.findByText('Drafted a penicillin-class antibiotic.')).toBeInTheDocument()
    expect(screen.getByText('not in report')).toBeInTheDocument()
    expect(screen.getByText(/2 failed checks/)).toBeInTheDocument()
  })

  it('links a failure to the step its check cites', async () => {
    renderAt('/failures')
    expect(await screen.findByRole('link', { name: '#7' })).toHaveAttribute('href', '/runs/7?step=1')
    expect(screen.getByRole('link', { name: '#9' })).toHaveAttribute('href', '/runs/9')
  })

  it('puts filters in the URL and sends them to the API', async () => {
    const router = renderAt('/failures?experiment_id=1')
    await screen.findByText('Drafted a penicillin-class antibiotic.')
    await userEvent.selectOptions(screen.getByLabelText('Check'), 'submitted_final')
    expect(router.state.location.search).toBe('?experiment_id=1&check=submitted_final')
    await vi.waitFor(() =>
      expect(requested).toContain('/api/failures?experiment_id=1&check=submitted_final&limit=100&offset=0'),
    )
  })

  it('says so when nothing failed', async () => {
    failures = { items: [], total: 0, limit: 100, offset: 0, checks: [] }
    renderAt('/failures')
    expect(await screen.findByText(/No failed checks yet/)).toBeInTheDocument()
  })
})

describe('trace viewer deep link', () => {
  it('opens at the step given by ?step=', () => {
    const scroll = vi.fn()
    Element.prototype.scrollIntoView = scroll
    render(
      <MemoryRouter initialEntries={['/runs/7?step=1']}>
        <RunView detail={runDetail()} />
      </MemoryRouter>,
    )
    expect(document.getElementById('step-1')).toHaveClass('flagged')
    expect(scroll).toHaveBeenCalled()
  })
})
