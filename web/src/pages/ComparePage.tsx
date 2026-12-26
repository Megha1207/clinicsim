import { useQuery } from '@tanstack/react-query'
import { useEffect } from 'react'
import { Link, useSearchParams } from 'react-router'
import { api } from '../api/client'
import type { RunSetStats } from '../api/types'
import { PairedBarChart } from '../components/charts'
import { Empty, ErrorBox, Loading } from '../components/QueryState'
import { Badge } from '../components/Status'
import { pct, score, seconds, usd } from '../lib/format'
import { defaultComparison, isSimulatedModel } from '../lib/defaults'

export function ComparePage() {
  const [search, setSearch] = useSearchParams()
  const options = useQuery({ queryKey: ['filters'], queryFn: api.filters })
  const a = search.get('a_model') ?? ''
  const b = search.get('b_model') ?? ''
  const aExp = search.get('a_experiment_id') ?? ''
  const bExp = search.get('b_experiment_id') ?? ''
  const ready = Boolean(a && b)
  const result = useQuery({
    queryKey: ['compare', a, b, aExp, bExp],
    queryFn: () =>
      api.compare({ a_model: a, b_model: b, a_experiment_id: aExp || null, b_experiment_id: bExp || null }),
    enabled: ready,
  })

  function set(key: string, value: string) {
    const next = new URLSearchParams(search)
    if (value) next.set(key, value)
    else next.delete(key)
    setSearch(next)
  }

  const models = options.data?.models ?? []
  const experiments = options.data?.experiments ?? []
  const realModels = models.filter((m) => !isSimulatedModel(m))
  const simulatedModels = models.filter(isSimulatedModel)

  // With nothing chosen yet, start on two real models, so the first view is real data.
  useEffect(() => {
    if (search.get('a_model') || search.get('b_model') || !options.data) return
    const pair = defaultComparison(options.data.models)
    if (pair) setSearch({ a_model: pair[0], b_model: pair[1] }, { replace: true })
  }, [options.data, search, setSearch])
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Compare two models</h1>
          <div className="subtle">Side by side on the scenarios both ran. Only evaluated runs count.</div>
        </div>
      </div>
      <div className="filters">
        {(['a', 'b'] as const).map((side) => (
          <div key={side} className="row card" style={{ padding: 10 }}>
            <strong>{side.toUpperCase()}</strong>
            <label className="field">
              Model
              <select value={side === 'a' ? a : b} onChange={(e) => set(`${side}_model`, e.target.value)}>
                <option value="">Choose…</option>
                <optgroup label="Real models">
                  {realModels.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </optgroup>
                {simulatedModels.length ? (
                  <optgroup label="Simulated (demo data)">
                    {simulatedModels.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </optgroup>
                ) : null}
              </select>
            </label>
            <label className="field">
              Experiment
              <select
                value={side === 'a' ? aExp : bExp}
                onChange={(e) => set(`${side}_experiment_id`, e.target.value)}
              >
                <option value="">Any</option>
                {experiments.map((x) => (
                  <option key={x.id} value={x.id}>
                    #{x.id} {x.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
        ))}
      </div>

      {!ready ? <Empty>Choose a model for A and for B.</Empty> : null}
      {ready && result.isPending ? <Loading what="Comparing" /> : null}
      {result.isError ? <ErrorBox error={result.error} /> : null}
      {result.data ? (
        result.data.scenarios.length === 0 ? (
          <Empty>These two have no scenario in common.</Empty>
        ) : (
          <>
            <div className="card table-wrap">
              <table>
                <thead>
                  <tr>
                    <th />
                    <th className="num">Runs</th>
                    <th className="num">Pass rate</th>
                    <th className="num">Mean score</th>
                    <th className="num">Mean latency</th>
                    <th className="num">Cost per run</th>
                    <th className="num">Total cost</th>
                    <th className="num">Not evaluated</th>
                  </tr>
                </thead>
                <tbody>
                  <SideRow label={`A: ${result.data.a_label}`} stats={result.data.a} />
                  <SideRow label={`B: ${result.data.b_label}`} stats={result.data.b} />
                </tbody>
              </table>
            </div>
            <PairedBarChart
              title="Pass rate by scenario"
              sub="Share of evaluated runs that passed every critical check"
              aLabel={result.data.a_label}
              bLabel={result.data.b_label}
              data={result.data.scenarios.map((s) => ({
                key: s.scenario_id,
                a: s.a.pass_rate ?? null,
                b: s.b.pass_rate ?? null,
              }))}
              format={pct}
              domainMax={1}
            />
            <div className="card table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Scenario</th>
                    <th className="num">A pass</th>
                    <th className="num">B pass</th>
                    <th className="num">A score</th>
                    <th className="num">B score</th>
                    <th className="num">A latency</th>
                    <th className="num">B latency</th>
                    <th>Better</th>
                    <th>Runs</th>
                  </tr>
                </thead>
                <tbody>
                  {result.data.scenarios.map((s) => (
                    <tr key={s.scenario_id}>
                      <td>{s.scenario_id}</td>
                      <td className="num">
                        {s.a.successes}/{s.a.n_runs}
                      </td>
                      <td className="num">
                        {s.b.successes}/{s.b.n_runs}
                      </td>
                      <td className="num">{score(s.a.mean_partial_score)}</td>
                      <td className="num">{score(s.b.mean_partial_score)}</td>
                      <td className="num">{seconds(s.a.mean_latency_s)}</td>
                      <td className="num">{seconds(s.b.mean_latency_s)}</td>
                      <td>
                        {s.winner === 'a' ? (
                          <Badge tone="good" icon="✓" label="A" />
                        ) : s.winner === 'b' ? (
                          <Badge tone="good" icon="✓" label="B" />
                        ) : (
                          <span className="tag">{s.winner ?? 'n/a'}</span>
                        )}
                      </td>
                      <td>
                        <Link to={`/?model=${encodeURIComponent(a)}&scenario=${s.scenario_id}`}>A</Link>
                        {' · '}
                        <Link to={`/?model=${encodeURIComponent(b)}&scenario=${s.scenario_id}`}>B</Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {result.data.only_a.length || result.data.only_b.length ? (
              <div className="subtle">
                Left out (ran on one side only): {[...result.data.only_a, ...result.data.only_b].join(', ')}
              </div>
            ) : null}
          </>
        )
      ) : null}
    </div>
  )
}

function SideRow({ label, stats }: { label: string; stats: RunSetStats }) {
  return (
    <tr>
      <td>
        <strong>{label}</strong>
      </td>
      <td className="num">{stats.n_runs}</td>
      <td className="num">{pct(stats.pass_rate)}</td>
      <td className="num">{score(stats.mean_partial_score)}</td>
      <td className="num">{seconds(stats.mean_latency_s)}</td>
      <td className="num">{usd(stats.mean_cost_usd)}</td>
      <td className="num">{usd(stats.total_cost_usd)}</td>
      <td className="num">{stats.excluded}</td>
    </tr>
  )
}
