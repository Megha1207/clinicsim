import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import { RouterProvider, createMemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ExperimentItem } from '../api/types'
import { routes } from '../router'

function exp(id: number, agents: string[]): ExperimentItem {
  return {
    id,
    name: `experiment ${id}`,
    status: 'completed',
    stop_reason: null,
    k: 1,
    agents,
    scenario_count: 20,
    run_count: 20,
    judge_id: null,
    created_at: '2026-12-01T00:00:00Z',
    heartbeat_at: null,
  }
}

const DEMO = ['tool_using:atlas-large', 'tool_using:swift-mini']
const FILTERS = {
  models: [],
  agents: [],
  scenarios: [],
  // Experiment 6 ran an agent no other experiment ran, so the newest comparable pair is 4 and 5.
  experiments: [exp(1, ['tool_using:lite']), exp(4, DEMO), exp(5, DEMO), exp(6, ['tool_using:flash'])],
  statuses: ['completed'],
}

let requested: string[] = []

beforeEach(() => {
  requested = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost')
      requested.push(`${url.pathname}${url.search}`)
      const body = url.pathname === '/api/runs/filters' ? FILTERS : undefined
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

function selected(label: string): string {
  return (screen.getByLabelText(label) as HTMLSelectElement).value
}

describe('regressions page', () => {
  it('starts on the newest two experiments that ran the same agents', async () => {
    const router = renderAt('/regressions')
    await waitFor(() => expect(selected('Base (before)')).toBe('4'))
    expect(selected('Head (after)')).toBe('5')
    const search = new URLSearchParams(router.state.location.search)
    expect(search.get('a_experiment_id')).toBe('4')
    expect(search.get('b_experiment_id')).toBe('5')
    await waitFor(() =>
      expect(requested.some((r) => r.startsWith('/api/analytics/regressions?a_experiment_id=4&b_experiment_id=5'))).toBe(
        true,
      ),
    )
  })

  it('keeps a choice made in the URL', async () => {
    renderAt('/regressions?a_experiment_id=1&b_experiment_id=6')
    await screen.findAllByRole('option', { name: /experiment 6/ })
    expect(selected('Base (before)')).toBe('1')
    expect(selected('Head (after)')).toBe('6')
  })
})
