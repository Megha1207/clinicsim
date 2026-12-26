import { useQuery } from '@tanstack/react-query'
import { useEffect } from 'react'
import { Link, useSearchParams } from 'react-router'
import { api } from '../api/client'
import type { RegressionRow } from '../api/types'
import { Empty, ErrorBox, Loading } from '../components/QueryState'
import { StatTile } from '../components/StatTile'
import { ChangeBadge } from '../components/Status'
import { defaultRegression } from '../lib/defaults'
import { delta, pct, score } from '../lib/format'

const MATCH = [
  { value: 'agent', label: 'Same agent and model' },
  { value: 'agent_kind', label: 'Same agent kind, any model' },
  { value: 'scenario', label: 'All runs per scenario' },
]

export function RegressionsPage() {
  const [search, setSearch] = useSearchParams()
  const options = useQuery({ queryKey: ['filters'], queryFn: api.filters })
  const base = search.get('a_experiment_id') ?? ''
  const head = search.get('b_experiment_id') ?? ''
  const match = search.get('match_on') ?? 'agent'
  const showAll = search.get('all') === '1'
  const ready = Boolean(base && head)
  const report = useQuery({
    queryKey: ['regressions', base, head, match],
    queryFn: () => api.regressions({ a_experiment_id: base, b_experiment_id: head, match_on: match }),
    enabled: ready,
  })

  function set(key: string, value: string) {
    const next = new URLSearchParams(search)
    if (value) next.set(key, value)
    else next.delete(key)
    setSearch(next)
  }

  const experiments = options.data?.experiments ?? []

  // With nothing chosen yet, start on the newest pair of comparable experiments.
  useEffect(() => {
    if (search.get('a_experiment_id') || search.get('b_experiment_id') || !options.data) return
    const pair = defaultRegression(options.data.experiments)
    if (pair) {
      setSearch({ a_experiment_id: String(pair[0]), b_experiment_id: String(pair[1]) }, { replace: true })
    }
  }, [options.data, search, setSearch])
  const rows = (report.data?.rows ?? []).filter((r) => showAll || r.change !== 'unchanged')
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Regressions</h1>
          <div className="subtle">
            Which scenarios got worse from a base experiment to a newer one. A pair regressed when
            its pass rate fell, or its pass rate held and its mean score fell by more than 0.05.
          </div>
        </div>
      </div>
      <div className="filters">
        {[
          { key: 'a_experiment_id', label: 'Base (before)', value: base },
          { key: 'b_experiment_id', label: 'Head (after)', value: head },
        ].map((f) => (
          <label key={f.key} className="field">
            {f.label}
            <select value={f.value} onChange={(e) => set(f.key, e.target.value)}>
              <option value="">Choose…</option>
              {experiments.map((x) => (
                <option key={x.id} value={x.id}>
                  #{x.id} {x.name}
                </option>
              ))}
            </select>
          </label>
        ))}
        <label className="field">
          Match runs by
          <select value={match} onChange={(e) => set('match_on', e.target.value)}>
            {MATCH.map((m) => (
              <option key={m.value} value={m.value}>
                {m.label}
              </option>
            ))}
          </select>
        </label>
        <label className="row" style={{ fontSize: 12 }}>
          <input type="checkbox" checked={showAll} onChange={(e) => set('all', e.target.checked ? '1' : '')} />
          Show unchanged
        </label>
      </div>

      {!ready ? <Empty>Choose a base and a head experiment.</Empty> : null}
      {ready && report.isPending ? <Loading what="Comparing experiments" /> : null}
      {report.isError ? <ErrorBox error={report.error} /> : null}
      {report.data ? (
        <>
          <div className="grid cols-4">
            <StatTile label="Regressed" value={String(report.data.regressed)} />
            <StatTile label="Improved" value={String(report.data.improved)} />
            <StatTile label="Unchanged" value={String(report.data.unchanged)} />
            <StatTile label="Pairs compared" value={String(report.data.rows.length)} />
          </div>
          <section className="card table-wrap">
            {rows.length === 0 ? (
              <Empty>Nothing changed.</Empty>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>Change</th>
                    <th>Agent</th>
                    <th>Scenario</th>
                    <th className="num">Pass before → after</th>
                    <th className="num">Δ pass</th>
                    <th className="num">Score before → after</th>
                    <th className="num">Δ score</th>
                    <th>Traces</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <Row key={`${r.key}-${r.scenario_id}`} row={r} />
                  ))}
                </tbody>
              </table>
            )}
          </section>
        </>
      ) : null}
    </div>
  )
}

function Row({ row }: { row: RegressionRow }) {
  const tone = (v: number | null | undefined) =>
    v === null || v === undefined || v === 0 ? undefined : v < 0 ? 'text-bad' : 'text-good'
  return (
    <tr>
      <td>
        <ChangeBadge change={row.change} />
      </td>
      <td>{row.key}</td>
      <td>{row.scenario_id}</td>
      <td className="num">
        {pct(row.base?.pass_rate)} → {pct(row.head?.pass_rate)}
      </td>
      <td className={`num ${tone(row.pass_rate_delta) ?? ''}`}>{delta(row.pass_rate_delta, true)}</td>
      <td className="num">
        {score(row.base?.mean_partial_score)} → {score(row.head?.mean_partial_score)}
      </td>
      <td className={`num ${tone(row.partial_score_delta) ?? ''}`}>{delta(row.partial_score_delta)}</td>
      <td>
        <RunLinks label="before" ids={row.base?.run_ids ?? []} />
        <RunLinks label="after" ids={row.head?.run_ids ?? []} />
      </td>
    </tr>
  )
}

function RunLinks({ label, ids }: { label: string; ids: number[] }) {
  if (!ids.length) return null
  return (
    <div className="row" style={{ gap: 6 }}>
      <span className="subtle">{label}</span>
      {ids.slice(0, 5).map((id) => (
        <Link key={id} to={`/runs/${id}`}>
          #{id}
        </Link>
      ))}
    </div>
  )
}
