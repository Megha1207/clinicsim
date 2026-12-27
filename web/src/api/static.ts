// The static data mode (VITE_DATA_MODE=static): the read-only GitHub Pages demo has no API,
// so the same calls read JSON files exported by `clinicsim export-static` into
// public/demo-data/. Single records (a run, an experiment) and every comparison the pages
// can ask for are exported as they are; the runs list, its overview charts and the failure
// explorer are filtered, aggregated and paged here, the way the API does it in Python
// (clinicsim/analytics: RunFilter, stats, the overview groups, the failures route).
import type { Params, ParamValue } from './client'
import { ApiError } from './errors'
import type {
  ExperimentItem,
  ExperimentSummary,
  FailureRow,
  Failures,
  FilterOptions,
  GroupStats,
  Meta,
  ModelComparison,
  Overview,
  RegressionReport,
  RunDetail,
  RunFacts,
  RunPage,
  RunSetStats,
  ScenarioItem,
} from './types'

export const DATA_ROOT = `${import.meta.env.BASE_URL}demo-data/`

const cache = new Map<string, Promise<unknown>>()

/** One exported file, fetched once. A missing file is a 404, like the API's. */
export function load<T>(path: string, missing = 'not part of the demo data'): Promise<T> {
  let hit = cache.get(path)
  if (!hit) {
    hit = fetch(`${DATA_ROOT}${path}`, { headers: { Accept: 'application/json' } }).then(
      async (response) => {
        // A static host answers an unknown path with its 404 page (HTML), sometimes with 200.
        const type = response.headers.get('content-type') ?? ''
        if (!response.ok || !type.includes('json')) {
          throw new ApiError(response.ok ? 404 : response.status, missing)
        }
        return response.json()
      },
    )
    hit.catch(() => cache.delete(path))
    cache.set(path, hit)
  }
  return hit as Promise<T>
}

export function clearCache() {
  cache.clear()
}

// --- Parameters ---------------------------------------------------------------------------

function values(params: Params, key: string): string[] {
  const value: ParamValue = params[key]
  if (value === null || value === undefined || value === '') return []
  return (Array.isArray(value) ? value : [value]).map(String).filter((v) => v !== '')
}

function one(params: Params, key: string): string {
  return values(params, key)[0] ?? ''
}

function int(params: Params, key: string, fallback: number): number {
  const n = Number(one(params, key))
  return one(params, key) !== '' && Number.isFinite(n) ? n : fallback
}

/** Stored times have no zone and are UTC; filter times come with one. */
function time(value: string): number {
  return Date.parse(/(Z|[+-]\d\d:?\d\d)$/.test(value) ? value : `${value}Z`)
}

/** `model` is a full spec or a bare id. A full spec matches runs whose provider is that one,
 *  or unknown (as clinicsim.analytics.data._model_matches). */
function modelMatches(f: RunFacts, model: string): boolean {
  const slash = model.indexOf('/')
  if (slash < 0) return f.model_id === model
  return f.model_id === model.slice(slash + 1) && (f.model_spec === model || f.model_spec == null)
}

/** The runs matching every run filter (RunFilter), in the given order. */
export function filterRuns(facts: RunFacts[], params: Params): RunFacts[] {
  const experiments = values(params, 'experiment_id').map(Number)
  const models = values(params, 'model')
  const agents = values(params, 'agent')
  const scenarios = values(params, 'scenario')
  const statuses = values(params, 'status')
  const passed = one(params, 'passed')
  const since = one(params, 'since')
  const until = one(params, 'until')
  return facts.filter(
    (f) =>
      (!experiments.length || (f.experiment_id != null && experiments.includes(f.experiment_id))) &&
      (!models.length || models.some((m) => modelMatches(f, m))) &&
      (!agents.length || agents.includes(f.agent_id)) &&
      (!scenarios.length || scenarios.includes(f.scenario_id)) &&
      (!statuses.length || statuses.includes(f.status)) &&
      (passed === '' || f.task_success === (passed === 'true')) &&
      (!since || time(f.created_at) >= time(since)) &&
      (!until || time(f.created_at) < time(until)),
  )
}

// --- Aggregates (clinicsim.analytics.compare.stats) ----------------------------------------

/** Python's round(x, digits): nearest, exact ties to even. */
export function pyRound(x: number, digits: number): number {
  const [whole, frac] = Math.abs(x).toFixed(20).split('.')
  if (frac.slice(digits) === `5${'0'.repeat(20 - digits - 1)}`) {
    const down = Number(`${whole}.${frac.slice(0, digits)}`)
    const last = Number(digits ? frac[digits - 1] : whole[whole.length - 1])
    const rounded = last % 2 === 0 ? down : Number((down + 10 ** -digits).toFixed(digits))
    return Math.sign(x) * rounded
  }
  return Number(x.toFixed(digits))
}

/** Python's sum() of floats (3.12+ adds with Neumaier compensation). */
export function pySum(xs: number[]): number {
  let s = 0
  let c = 0
  for (const x of xs) {
    const t = s + x
    c += Math.abs(s) >= Math.abs(x) ? s - t + x : x - t + s
    s = t
  }
  return xs.length ? s + c : 0
}

const round4 = (x: number) => pyRound(x, 4)
const mean = (xs: number[]) => (xs.length ? round4(pySum(xs) / xs.length) : null)

export function stats(facts: RunFacts[]): RunSetStats {
  const evaluated = facts.filter((f) => f.task_success != null)
  const n = evaluated.length
  const successes = evaluated.filter((f) => f.task_success).length
  const costs = facts.map((f) => f.cost_usd)
  const known = costs.every((c) => c != null)
  const total = known ? pyRound(pySum(costs as number[]), 6) : null
  return {
    n_runs: n,
    excluded: facts.length - n,
    successes,
    pass_rate: n ? round4(successes / n) : null,
    mean_partial_score: mean(
      evaluated.map((f) => f.partial_score).filter((p): p is number => p != null),
    ),
    mean_latency_s: mean(evaluated.map((f) => f.latency_s)),
    mean_cost_usd: total != null && facts.length ? round4(total / facts.length) : null,
    total_cost_usd: total,
    total_input_tokens: facts.reduce((a, f) => a + f.input_tokens, 0),
    total_output_tokens: facts.reduce((a, f) => a + f.output_tokens, 0),
    run_ids: facts.map((f) => f.run_id),
  }
}

function groups(facts: RunFacts[], key: (f: RunFacts) => string): GroupStats[] {
  const by = new Map<string, RunFacts[]>()
  for (const f of facts) {
    const k = key(f)
    by.set(k, [...(by.get(k) ?? []), f])
  }
  return [...by.keys()]
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
    .map((k) => ({ key: k, stats: stats(by.get(k)!) }))
}

export function overview(facts: RunFacts[]): Overview {
  return {
    by_model: groups(facts, (f) => f.model_spec || f.model_id || 'scripted'),
    by_agent: groups(facts, (f) => f.agent_id),
    by_scenario: groups(facts, (f) => f.scenario_id),
  }
}

// --- Precomputed queries ------------------------------------------------------------------

/** The exported file key for a query (clinicsim.demo.static_export.slug). */
export function slug(params: Record<string, string>): string {
  return Object.keys(params)
    .filter((k) => params[k] !== '')
    .sort()
    .map((k) => `${k}=${params[k]}`)
    .join('__')
    .replace(/[^A-Za-z0-9.=_-]/g, '_')
}

const SIDES_REQUIRED = 'each side needs at least one of: model, agent, experiment_id, since, until'

function sides(params: Params, keys: string[]): Record<string, string> {
  const picked: Record<string, string> = {}
  for (const k of keys) picked[k] = one(params, k)
  for (const side of ['a', 'b']) {
    if (!keys.some((k) => k.startsWith(`${side}_`) && picked[k])) throw new ApiError(422, SIDES_REQUIRED)
  }
  return picked
}

// --- The API, from files ------------------------------------------------------------------

const facts = () => load<RunFacts[]>('runs.json')

export const staticApi = {
  meta: () => load<Meta>('meta.json'),
  filters: () => load<FilterOptions>('filters.json'),
  experiments: () => load<ExperimentItem[]>('experiments.json'),
  scenarios: () => load<ScenarioItem[]>('scenarios.json'),
  run: (id: number) => load<RunDetail>(`runs/${id}.json`, `run ${id} is not part of the demo data`),
  experiment: (id: number) =>
    load<ExperimentSummary>(`experiments/${id}.json`, `experiment ${id} is not part of the demo data`),

  runs: async (params: Params): Promise<RunPage> => {
    const matched = filterRuns(await facts(), params)
    if (one(params, 'order') !== 'oldest') matched.reverse()
    const limit = int(params, 'limit', 50)
    const offset = int(params, 'offset', 0)
    return { items: matched.slice(offset, offset + limit), total: matched.length, limit, offset }
  },

  overview: async (params: Params): Promise<Overview> => overview(filterRuns(await facts(), params)),

  failures: async (params: Params): Promise<Failures> => {
    const [all, rows] = await Promise.all([facts(), load<FailureRow[]>('failures.json')])
    // Failures come from evaluated runs only: the route replaces any status filter.
    const runIds = new Set(filterRuns(all, { ...params, status: 'completed' }).map((f) => f.run_id))
    const unfiltered = rows.filter((r) => runIds.has(r.run_id))
    const checks = values(params, 'check')
    const severities = values(params, 'severity')
    const matched = unfiltered.filter(
      (r) => (!checks.length || checks.includes(r.check)) && (!severities.length || severities.includes(r.severity)),
    )
    const limit = int(params, 'limit', 200)
    const offset = int(params, 'offset', 0)
    return {
      items: matched.slice(offset, offset + limit),
      total: matched.length,
      limit,
      offset,
      checks: [...new Set(unfiltered.map((r) => r.check))].sort(),
    }
  },

  compare: async (params: Params): Promise<ModelComparison> => {
    const key = slug(sides(params, ['a_model', 'b_model', 'a_experiment_id', 'b_experiment_id']))
    return load<ModelComparison>(`compare/${key}.json`, 'This comparison is not part of the demo data.')
  },

  regressions: async (params: Params): Promise<RegressionReport> => {
    const picked = sides(params, ['a_experiment_id', 'b_experiment_id'])
    const key = slug({ ...picked, match_on: one(params, 'match_on') || 'agent' })
    return load<RegressionReport>(`regressions/${key}.json`, 'This comparison is not part of the demo data.')
  },

  reportUrl: (experimentId: number) => `${DATA_ROOT}experiments/${experimentId}/report.txt`,
}
