import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router'
import { api } from '../api/client'
import type { FilterOptions, GroupStats } from '../api/types'
import { HBarChart } from '../components/charts'
import { Empty, ErrorBox, Loading } from '../components/QueryState'
import { StatTile } from '../components/StatTile'
import { RunStatus, SourceTag } from '../components/Status'
import { compact, dateTime, pct, score, seconds, usd } from '../lib/format'
import { type RunFilterKey, useRunFilters } from '../lib/filters'

const PAGE_SIZE = 50

export function RunsPage() {
  const { filters, page, set, clear } = useRunFilters()
  const navigate = useNavigate()
  const options = useQuery({ queryKey: ['filters'], queryFn: api.filters })
  const overview = useQuery({
    queryKey: ['overview', filters],
    queryFn: () => api.overview(filters),
    placeholderData: keepPreviousData,
  })
  const runs = useQuery({
    queryKey: ['runs', filters, page],
    queryFn: () => api.runs({ ...filters, limit: PAGE_SIZE, offset: page * PAGE_SIZE }),
    placeholderData: keepPreviousData,
  })
  const experimentNames = new Map(options.data?.experiments.map((e) => [e.id, e.name]))
  const total = overviewTotals(overview.data?.by_model ?? [])
  const filtered = Object.keys(filters).length > 0

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Runs</h1>
          <div className="subtle">Every agent run, newest first. Click a run to open its trace.</div>
        </div>
      </div>

      <FilterBar options={options.data} filters={filters} set={set} clear={filtered ? clear : null} />

      <div className="grid cols-4">
        <StatTile label="Runs" value={compact(total.runs)} sub={`${total.excluded} not evaluated`} />
        <StatTile label="Pass rate" value={pct(total.passRate)} sub="evaluated runs" />
        <StatTile label="Mean latency" value={seconds(total.latency)} sub="per evaluated run" />
        <StatTile
          label="Total cost"
          value={usd(total.cost)}
          sub={total.cost === null ? 'some prices unknown' : 'upper bound'}
        />
      </div>

      {overview.isError ? <ErrorBox error={overview.error} /> : null}
      {overview.data && overview.data.by_model.length ? (
        <div className="grid cols-3">
          <HBarChart
            title="Pass rate by model"
            sub="Evaluated runs only"
            data={overview.data.by_model.map((g) => ({ key: g.key, value: g.stats.pass_rate ?? null }))}
            format={pct}
            domainMax={1}
          />
          <HBarChart
            title="Mean latency per run"
            sub="Wall-clock, including retries and rate-limit waits"
            data={overview.data.by_model.map((g) => ({ key: g.key, value: g.stats.mean_latency_s ?? null }))}
            format={seconds}
          />
          <HBarChart
            title="Mean cost per run"
            sub="Upper bound; $0 on free tiers and local models"
            data={overview.data.by_model.map((g) => ({ key: g.key, value: g.stats.mean_cost_usd ?? null }))}
            format={usd}
          />
        </div>
      ) : null}

      <section className="card">
        {runs.isPending ? <Loading what="Loading runs" /> : null}
        {runs.isError ? <ErrorBox error={runs.error} /> : null}
        {runs.data && runs.data.items.length === 0 ? <Empty>No runs match these filters.</Empty> : null}
        {runs.data && runs.data.items.length > 0 ? (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>When</th>
                    <th>Agent</th>
                    <th>Scenario</th>
                    <th>Outcome</th>
                    <th className="num">Score</th>
                    <th className="num">Latency</th>
                    <th className="num">Cost</th>
                    <th className="num">Tokens in/out</th>
                    <th>Experiment</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.data.items.map((run) => (
                    <tr
                      key={run.run_id}
                      className="clickable"
                      onClick={() => navigate(`/runs/${run.run_id}`)}
                    >
                      <td>
                        <a href={`/runs/${run.run_id}`} onClick={(e) => e.preventDefault()}>
                          #{run.run_id}
                        </a>
                      </td>
                      <td>{dateTime(run.created_at)}</td>
                      <td>
                        {run.agent_id} <SourceTag model={run.model_spec} />
                      </td>
                      <td>{run.scenario_id}</td>
                      <td>
                        <RunStatus run={run} />
                      </td>
                      <td className="num">{score(run.partial_score)}</td>
                      <td className="num">{seconds(run.latency_s)}</td>
                      <td className="num">{usd(run.cost_usd)}</td>
                      <td className="num">
                        {compact(run.input_tokens)} / {compact(run.output_tokens)}
                      </td>
                      <td className="subtle">
                        {run.experiment_id ? experimentNames.get(run.experiment_id) ?? run.experiment_id : '-'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Pager page={page} total={runs.data.total} onPage={(p) => set('page', p ? String(p) : null)} />
          </>
        ) : null}
      </section>
    </div>
  )
}

function overviewTotals(groups: GroupStats[]) {
  let runs = 0
  let excluded = 0
  let successes = 0
  let latencyWeighted = 0
  let cost: number | null = 0
  for (const g of groups) {
    const s = g.stats
    runs += s.n_runs + s.excluded
    excluded += s.excluded
    successes += s.successes
    latencyWeighted += (s.mean_latency_s ?? 0) * s.n_runs
    cost = cost === null || s.total_cost_usd === null || s.total_cost_usd === undefined ? null : cost + s.total_cost_usd
  }
  const evaluated = runs - excluded
  return {
    runs,
    excluded,
    passRate: evaluated ? successes / evaluated : null,
    latency: evaluated ? latencyWeighted / evaluated : null,
    cost: groups.length ? cost : null,
  }
}

const SELECTS: { key: RunFilterKey; label: string; source: keyof FilterOptions }[] = [
  { key: 'model', label: 'Model', source: 'models' },
  { key: 'agent', label: 'Agent', source: 'agents' },
  { key: 'scenario', label: 'Scenario', source: 'scenarios' },
  { key: 'status', label: 'Status', source: 'statuses' },
]

function FilterBar({
  options,
  filters,
  set,
  clear,
}: {
  options: FilterOptions | undefined
  filters: Record<string, unknown>
  set: (key: RunFilterKey, value: string | null) => void
  clear: (() => void) | null
}) {
  const value = (key: RunFilterKey) => {
    const v = filters[key]
    return Array.isArray(v) ? String(v[0]) : v === undefined ? '' : String(v)
  }
  return (
    <div className="filters" role="search">
      {SELECTS.map(({ key, label, source }) => (
        <label key={key} className="field">
          {label}
          <select value={value(key)} onChange={(e) => set(key, e.target.value || null)}>
            <option value="">All</option>
            {((options?.[source] as string[] | undefined) ?? []).map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </select>
        </label>
      ))}
      <label className="field">
        Experiment
        <select value={value('experiment_id')} onChange={(e) => set('experiment_id', e.target.value || null)}>
          <option value="">All</option>
          {(options?.experiments ?? []).map((e) => (
            <option key={e.id} value={e.id}>
              #{e.id} {e.name}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        Result
        <select value={value('passed')} onChange={(e) => set('passed', e.target.value || null)}>
          <option value="">Any</option>
          <option value="true">Passed</option>
          <option value="false">Failed</option>
        </select>
      </label>
      <label className="field">
        From
        <input
          type="date"
          value={value('since').slice(0, 10)}
          onChange={(e) => set('since', e.target.value ? `${e.target.value}T00:00:00Z` : null)}
        />
      </label>
      <label className="field">
        To
        <input
          type="date"
          value={value('until') ? shiftDay(value('until'), -1) : ''}
          onChange={(e) => set('until', e.target.value ? nextDay(e.target.value) : null)}
        />
      </label>
      {clear ? (
        <button type="button" onClick={clear}>
          Clear filters
        </button>
      ) : null}
    </div>
  )
}

/** "To" is inclusive in the UI; the API's `until` is exclusive (the next midnight). */
function nextDay(date: string): string {
  return `${shiftDay(date, 1)}T00:00:00Z`
}

function shiftDay(dateOrIso: string, days: number): string {
  const d = new Date(`${dateOrIso.slice(0, 10)}T00:00:00Z`)
  d.setUTCDate(d.getUTCDate() + days)
  return d.toISOString().slice(0, 10)
}

function Pager({ page, total, onPage }: { page: number; total: number; onPage: (p: number) => void }) {
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE))
  return (
    <div className="row" style={{ justifyContent: 'space-between', marginTop: 12 }}>
      <span className="subtle">
        {total.toLocaleString('en-US')} runs · page {page + 1} of {pages}
      </span>
      <div className="row">
        <button type="button" disabled={page === 0} onClick={() => onPage(page - 1)}>
          Previous
        </button>
        <button type="button" disabled={page + 1 >= pages} onClick={() => onPage(page + 1)}>
          Next
        </button>
      </div>
    </div>
  )
}
