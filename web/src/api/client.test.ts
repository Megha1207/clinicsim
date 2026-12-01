import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, getJSON, toQuery } from './client'

describe('toQuery', () => {
  it('repeats array values and drops empty ones', () => {
    expect(toQuery({ model: ['a', 'b'], passed: false, agent: '', x: null })).toBe(
      '?model=a&model=b&passed=false',
    )
    expect(toQuery({})).toBe('')
  })
})

describe('getJSON', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('raises the API error detail', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify({ detail: 'run 9 not found' }), { status: 404 })),
    )
    await expect(getJSON('/api/runs/9')).rejects.toEqual(new ApiError(404, 'run 9 not found'))
  })
})
