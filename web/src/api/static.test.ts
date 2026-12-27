import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { runFacts } from '../test/fixtures'
import { ApiError } from './errors'
import { clearCache, filterRuns, pyRound, pySum, slug, staticApi, stats } from './static'
import type { ModelComparison, RunFacts, RunSetStats } from './types'

describe('pyRound', () => {
  it('rounds like Python: nearest, exact ties to even', () => {
    expect(pyRound(0.12345, 4)).toBe(0.1235) // 0.12345 is stored just above the tie
    expect(pyRound(0.03125, 4)).toBe(0.0312) // an exact tie: to even
    expect(pyRound(0.09375, 4)).toBe(0.0938)
    expect(pyRound(2 / 3, 4)).toBe(0.6667)
    expect(pyRound(1.0000005, 6)).toBe(1.000001)
    expect(pyRound(0, 4)).toBe(0)
  })
})

describe('pySum', () => {
  it('adds with compensation, as Python 3.12 does', () => {
    expect(pySum([0.1, 0.2, 0.3])).toBe(0.6) // a plain left-to-right sum gives 0.6000000000000001
    expect(pySum([1e16, 1, -1e16])).toBe(1)
    expect(pySum([])).toBe(0)
  })
})

describe('filterRuns', () => {
  const facts = [
    runFacts({ run_id: 1, model_id: 'm', model_spec: 'gemini/m', task_success: true, created_at: '2026-12-01T10:00:00' }),
    runFacts({ run_id: 2, model_id: 'm', model_spec: null, task_success: false, created_at: '2026-12-02T10:00:00' }),
    runFacts({ run_id: 3, model_id: 'm', model_spec: 'groq/m', task_success: null, status: 'infra_error', created_at: '2026-12-03T10:00:00' }),
  ]
  const ids = (params: Record<string, string | string[]>) => filterRuns(facts, params).map((f) => f.run_id)

  it('matches a full model spec, or runs with no recorded provider', () => {
    expect(ids({ model: 'gemini/m' })).toEqual([1, 2])
    expect(ids({ model: 'm' })).toEqual([1, 2, 3])
    expect(ids({ model: ['gemini/m', 'groq/m'] })).toEqual([1, 2, 3])
  })

  it('filters on pass/fail, status and a UTC time window', () => {
    expect(ids({ passed: 'true' })).toEqual([1])
    expect(ids({ passed: 'false' })).toEqual([2])
    expect(ids({ status: 'infra_error' })).toEqual([3])
    expect(ids({ since: '2026-12-02T00:00:00Z', until: '2026-12-03T00:00:00Z' })).toEqual([2])
    expect(ids({ experiment_id: '99' })).toEqual([])
  })
})

describe('stats', () => {
  it('counts only evaluated runs towards rates, and any unknown price makes cost unknown', () => {
    const s = stats([
      runFacts({ run_id: 1, task_success: true, partial_score: 1, latency_s: 2, cost_usd: 0.001 }),
      runFacts({ run_id: 2, task_success: false, partial_score: 0.5, latency_s: 4, cost_usd: 0.002 }),
      runFacts({ run_id: 3, task_success: null, partial_score: null, latency_s: 9, cost_usd: 0 }),
    ])
    expect(s).toMatchObject({
      n_runs: 2,
      excluded: 1,
      successes: 1,
      pass_rate: 0.5,
      mean_partial_score: 0.75,
      mean_latency_s: 3,
      total_cost_usd: 0.003,
      mean_cost_usd: 0.001,
      run_ids: [1, 2, 3],
    })
    expect(stats([runFacts({ cost_usd: null })]).total_cost_usd).toBeNull()
    expect(stats([]).pass_rate).toBeNull()
  })
})

describe('slug', () => {
  it('builds the exporter file key: sorted, empty values left out', () => {
    expect(slug({ b_model: 'gemini/x-1.5', a_experiment_id: '15', a_model: '' })).toBe(
      'a_experiment_id=15__b_model=gemini_x-1.5',
    )
  })
})

// The exported demo data, read from disk: the browser's aggregates must agree with the ones
// the exporter computed in Python.
const FILES = import.meta.glob<string>(
  ['../../public/demo-data/*.json', '../../public/demo-data/compare/*.json'],
  { eager: true, query: '?raw', import: 'default' },
)
const read = <T,>(path: string): T => JSON.parse(FILES[`../../public/demo-data/${path}`]) as T

describe('the exported demo data', () => {
  const runs = read<RunFacts[]>('runs.json')
  const manifest = read<{ experiments: number[]; files: string[] }>('manifest.json')
  const [first, second] = manifest.experiments

  it('lists every file it holds, including one per run', () => {
    for (const f of runs) expect(manifest.files).toContain(`runs/${f.run_id}.json`)
  })

  it('gives the same per-scenario stats in the browser as in Python', () => {
    const key = slug({ a_experiment_id: String(first), b_experiment_id: String(second) })
    const comparison = read<ModelComparison>(`compare/${key}.json`)
    expect(comparison.scenarios.length).toBeGreaterThan(0)
    for (const row of comparison.scenarios) {
      for (const [side, experiment] of [['a', first], ['b', second]] as const) {
        const mine = stats(filterRuns(runs, { experiment_id: String(experiment), scenario: row.scenario_id }))
        expect(mine, `${row.scenario_id} ${side}`).toEqual(row[side] as RunSetStats)
      }
    }
  })
})

describe('staticApi', () => {
  let served: Record<string, unknown>
  beforeEach(() => {
    clearCache()
    served = {
      'runs.json': [
        runFacts({ run_id: 1, experiment_id: 15, task_success: true }),
        runFacts({ run_id: 2, experiment_id: 15, task_success: false }),
        runFacts({ run_id: 3, experiment_id: 17, task_success: false }),
      ],
      'failures.json': [
        { run_id: 3, check: 'b', severity: 'critical' },
        { run_id: 2, check: 'a', severity: 'minor' },
        { run_id: 2, check: 'b', severity: 'critical' },
      ],
    }
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const path = String(input).replace(/^.*demo-data\//, '')
        return path in served
          ? new Response(JSON.stringify(served[path]), { headers: { 'content-type': 'application/json' } })
          : new Response('<html>not found</html>', { status: 200, headers: { 'content-type': 'text/html' } })
      }),
    )
  })
  afterEach(() => vi.unstubAllGlobals())

  it('filters, orders and pages runs', async () => {
    const page = await staticApi.runs({ experiment_id: '15', limit: 1, offset: 0 })
    expect(page.total).toBe(2)
    expect(page.items.map((f) => f.run_id)).toEqual([2]) // newest first
  })

  it('filters failures by run, check and severity, listing checks before the check filter', async () => {
    const result = await staticApi.failures({ experiment_id: '15', severity: 'critical' })
    expect(result.items.map((r) => [r.run_id, r.check])).toEqual([[2, 'b']])
    expect(result.checks).toEqual(['a', 'b'])
  })

  it('answers a file the host does not have with a 404', async () => {
    await expect(staticApi.run(999)).rejects.toEqual(new ApiError(404, 'run 999 is not part of the demo data'))
  })

  it('needs something on each side of a comparison, as the API does', async () => {
    await expect(staticApi.compare({ a_model: 'x' })).rejects.toMatchObject({ status: 422 })
  })
})
