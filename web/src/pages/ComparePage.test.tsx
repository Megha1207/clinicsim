import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import { RouterProvider, createMemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { routes } from '../router'

const FILTERS = {
  models: ['demo/atlas-large', 'demo/swift-mini', 'gemini/gemini-3.5-flash-lite', 'gemini/gemini-3.8-flash'],
  agents: [],
  scenarios: [],
  experiments: [],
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

function selectedModels(): string[] {
  return screen.getAllByLabelText('Model').map((el) => (el as HTMLSelectElement).value)
}

describe('compare page', () => {
  it('starts on two real models when nothing is chosen', async () => {
    const router = renderAt('/compare')
    await waitFor(() =>
      expect(selectedModels()).toEqual(['gemini/gemini-3.5-flash-lite', 'gemini/gemini-3.8-flash']),
    )
    const search = new URLSearchParams(router.state.location.search)
    expect(search.get('a_model')).toBe('gemini/gemini-3.5-flash-lite')
    expect(search.get('b_model')).toBe('gemini/gemini-3.8-flash')
    await waitFor(() => expect(requested.some((r) => r.startsWith('/api/analytics/compare?'))).toBe(true))
    // Real and simulated models are listed apart.
    expect(screen.getAllByRole('group', { name: 'Simulated (demo data)' })).toHaveLength(2)
  })

  it('keeps a choice made in the URL', async () => {
    renderAt('/compare?a_model=demo/atlas-large&b_model=demo/swift-mini')
    await screen.findAllByRole('group', { name: 'Simulated (demo data)' })
    expect(selectedModels()).toEqual(['demo/atlas-large', 'demo/swift-mini'])
  })
})
