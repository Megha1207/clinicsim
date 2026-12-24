// A small typed client for the ClinicSim API. Same origin by default (Vite proxies /api in
// development; FastAPI serves the built app in production). VITE_API_BASE overrides it.
import type {
  ExperimentItem,
  ExperimentSummary,
  Failures,
  FilterOptions,
  Meta,
  ModelComparison,
  Overview,
  RegressionReport,
  RunDetail,
  RunPage,
  ScenarioItem,
} from './types'

const BASE: string = import.meta.env.VITE_API_BASE ?? ''

export type ParamValue = string | number | boolean | readonly (string | number)[] | null | undefined
export type Params = Record<string, ParamValue>

export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

/** `?a=1&model=x&model=y`: arrays repeat the key; empty values are left out. */
export function toQuery(params: Params = {}): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined || value === '') continue
    const values = Array.isArray(value) ? value : [value]
    for (const v of values) search.append(key, String(v))
  }
  const query = search.toString()
  return query ? `?${query}` : ''
}

export async function getJSON<T>(path: string, params?: Params): Promise<T> {
  const response = await fetch(`${BASE}${path}${toQuery(params)}`, {
    headers: { Accept: 'application/json' },
  })
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = await response.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      // not JSON: keep the status text
    }
    throw new ApiError(response.status, detail || `HTTP ${response.status}`)
  }
  return (await response.json()) as T
}

export const api = {
  meta: () => getJSON<Meta>('/api/meta'),
  runs: (params: Params) => getJSON<RunPage>('/api/runs', params),
  filters: () => getJSON<FilterOptions>('/api/runs/filters'),
  run: (id: number) => getJSON<RunDetail>(`/api/runs/${id}`),
  experiments: () => getJSON<ExperimentItem[]>('/api/experiments'),
  experiment: (id: number) => getJSON<ExperimentSummary>(`/api/experiments/${id}`),
  failures: (params: Params) => getJSON<Failures>('/api/failures', params),
  scenarios: () => getJSON<ScenarioItem[]>('/api/scenarios'),
  overview: (params: Params) => getJSON<Overview>('/api/analytics/overview', params),
  compare: (params: Params) => getJSON<ModelComparison>('/api/analytics/compare', params),
  regressions: (params: Params) => getJSON<RegressionReport>('/api/analytics/regressions', params),
  reportUrl: (experimentId: number) => `${BASE}/api/experiments/${experimentId}/report.md`,
}
