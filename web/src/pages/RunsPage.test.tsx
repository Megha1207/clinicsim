import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { RouterProvider, createMemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { routes } from '../router'
import { runFacts, stats } from '../test/fixtures'

const RESPONSES: Record<string, unknown> = {
  '/api/meta': { version: '0.1.0', evaluator_version: '3', read_only: true, demo: true, database: 'sqlite' },
  '/api/runs/filters': {
    models: ['demo/atlas-large', 'demo/swift-mini'],
    agents: ['tool_using:atlas-large'],
    scenarios: ['allergy-in-notes'],
    experiments: [],
    statuses: ['completed'],
  },
  '/api/analytics/overview': {
    by_model: [
      { key: 'demo/atlas-large', stats: stats({ pass_rate: 0.9 }) },
      { key: 'demo/swift-mini', stats: stats({ pass_rate: 0.6 }) },
    ],
    by_agent: [],
    by_scenario: [],
  },
  '/api/runs': {
    items: [runFacts(), runFacts({ run_id: 8, task_success: true, partial_score: 1 })],
    total: 2,
    limit: 50,
    offset: 0,
  },
}

let requested: string[] = []

beforeEach(() => {
  requested = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), 'http://localhost')
      requested.push(`${url.pathname}${url.search}`)
      const body = RESPONSES[url.pathname]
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

describe('runs page', () => {
  it('lists runs with their outcome and labels demo data', async () => {
    renderAt('/')
    expect(await screen.findByText('#7')).toBeInTheDocument()
    expect(screen.getByText('fail')).toBeInTheDocument()
    expect(screen.getByText('pass')).toBeInTheDocument()
    expect(await screen.findByText(/Demo data\./)).toBeInTheDocument()
    expect(screen.getByRole('figure', { name: 'Pass rate by model' })).toBeInTheDocument()
  })

  it('puts filters in the URL and sends them to the API', async () => {
    const router = renderAt('/')
    await screen.findByText('#7')
    await userEvent.selectOptions(screen.getByLabelText('Model'), 'demo/swift-mini')
    expect(router.state.location.search).toBe('?model=demo%2Fswift-mini')
    await vi.waitFor(() =>
      expect(requested.some((r) => r.startsWith('/api/runs?model=demo%2Fswift-mini'))).toBe(true),
    )
  })

  it('opens a run from the table', async () => {
    const router = renderAt('/')
    await userEvent.click(await screen.findByText('#7'))
    expect(router.state.location.pathname).toBe('/runs/7')
  })
})
