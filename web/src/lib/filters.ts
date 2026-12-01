// Run filters live in the URL, so every view is shareable and survives a reload.
import { useSearchParams } from 'react-router'
import type { Params } from '../api/client'

export const RUN_FILTER_KEYS = [
  'model',
  'agent',
  'scenario',
  'experiment_id',
  'status',
  'passed',
  'since',
  'until',
] as const

export type RunFilterKey = (typeof RUN_FILTER_KEYS)[number]

export function useRunFilters() {
  const [search, setSearch] = useSearchParams()
  const filters: Params = {}
  for (const key of RUN_FILTER_KEYS) {
    const values = search.getAll(key)
    if (values.length === 1) filters[key] = values[0]
    else if (values.length > 1) filters[key] = values
  }
  const page = Math.max(0, Number(search.get('page') ?? '0') || 0)

  function set(key: RunFilterKey | 'page', value: string | null) {
    const next = new URLSearchParams(search)
    next.delete(key)
    if (value) next.set(key, value)
    if (key !== 'page') next.delete('page')
    setSearch(next)
  }

  function clear() {
    setSearch(new URLSearchParams())
  }

  return { filters, page, set, clear, search }
}
