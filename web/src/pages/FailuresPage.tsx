// Every failed check across runs, filterable, each linking to the step it cites.
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router'
import { type Params, api } from '../api/client'
import type { FailureRow } from '../api/types'
import { Empty, ErrorBox, Loading } from '../components/QueryState'
import { Badge } from '../components/Status'

const PAGE_SIZE = 100
const KEYS = ['experiment_id', 'agent', 'scenario', 'check', 'severity'] as const
type Key = (typeof KEYS)[number]
const SEVERITIES = ['critical', 'major', 'minor']

function runLink(f: Pick<FailureRow, 'run_id' | 'step_refs'>): string {
  const step = f.step_refs?.[0]
  return step === undefined ? `/runs/${f.run_id}` : `/runs/${f.run_id}?step=${step}`
}

export function FailuresPage() {
  const [search, setSearch] = useSearchParams()
  const filters: Params = {}
  for (const key of KEYS) {
    const value = search.get(key)
    if (value) filters[key] = value
  }
  const page = Math.max(0, Number(search.get('page') ?? '0') || 0)
  const options = useQuery({ queryKey: ['filters'], queryFn: api.filters })
  const failures = useQuery({
    queryKey: ['failures', filters, page],
    queryFn: () => api.failures({ ...filters, limit: PAGE_SIZE, offset: page * PAGE_SIZE }),
    placeholderData: keepPreviousData,
  })

  function set(key: Key | 'page', value: string | null) {
    const next = new URLSearchParams(search)
    next.delete(key)
    if (value) next.set(key, value)
    if (key !== 'page') next.delete('page')
    setSearch(next)
  }

  const o = options.data
  const select = (key: Key, label: string, values: { value: string; label: string }[]) => (
    <label className="field">
      <span>{label}</span>
      <select value={search.get(key) ?? ''} onChange={(e) => set(key, e.target.value || null)}>
        <option value="">All</option>
        {values.map((v) => (
          <option key={v.value} value={v.value}>
            {v.label}
          </option>
        ))}
      </select>
    </label>
  )
  const plain = (xs: string[] = []) => xs.map((x) => ({ value: x, label: x }))
  const data = failures.data
  const total = data?.total ?? 0
  const notCounted = data?.items.filter((f) => !f.counted_in_report).length ?? 0

  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Failures</h1>
          <div className="subtle">
            Every failed check in the latest evaluation of each run, newest run first. Click a run to open its trace
            at the step the check cites.
          </div>
        </div>
      </div>

      <div className="filters card">
        {select(
          'experiment_id',
          'Experiment',
          (o?.experiments ?? []).map((e) => ({ value: String(e.id), label: `#${e.id} ${e.name}` })),
        )}
        {select('agent', 'Agent', plain(o?.agents))}
        {select('scenario', 'Scenario', plain(o?.scenarios))}
        {select('check', 'Check', plain(data?.checks))}
        {select('severity', 'Severity', plain(SEVERITIES))}
        {Object.keys(filters).length ? (
          <button type="button" className="link" onClick={() => setSearch(new URLSearchParams())}>
            Clear filters
          </button>
        ) : null}
      </div>

      <section className="card table-wrap">
        {failures.isPending ? <Loading what="Loading failures" /> : null}
        {failures.isError ? <ErrorBox error={failures.error} /> : null}
        {data && data.items.length === 0 ? (
          <Empty>
            {Object.keys(filters).length
              ? 'No failed checks match these filters.'
              : 'No failed checks yet. Run clinicsim experiment, or clinicsim seed for demo data.'}
          </Empty>
        ) : null}
        {data && data.items.length ? (
          <>
            <div className="subtle" style={{ marginBottom: 8 }}>
              {total} failed check{total === 1 ? '' : 's'}
              {notCounted
                ? `. ${notCounted} on this page are not counted in an experiment report (run outside an experiment, or its agent and scenario have fewer than k evaluated runs).`
                : ''}
            </div>
            <table aria-label="Failures">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Agent</th>
                  <th>Scenario</th>
                  <th>Check</th>
                  <th>Severity</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((f, i) => (
                  <tr key={`${f.run_id}-${f.check}-${f.ref}-${i}`}>
                    <td>
                      <Link to={runLink(f)}>#{f.run_id}</Link>
                      <div className="subtle" style={{ fontSize: 12 }}>
                        {f.experiment_id ? `exp #${f.experiment_id} · ` : ''}repeat {f.repeat}
                      </div>
                    </td>
                    <td>{f.agent_id}</td>
                    <td>{f.scenario_id}</td>
                    <td>
                      <code>{f.check}</code>
                      <div className="subtle">{f.ref}</div>
                    </td>
                    <td>
                      <Badge tone={f.severity === 'critical' ? 'critical' : 'serious'} icon="✕" label={f.severity} />
                    </td>
                    <td style={{ maxWidth: 480 }}>
                      {f.explanation}
                      {f.counted_in_report ? null : (
                        <div>
                          <span className="tag" title="Not counted in an experiment report">
                            not in report
                          </span>
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {total > PAGE_SIZE ? (
              <div className="row" style={{ marginTop: 8 }}>
                <button type="button" disabled={page === 0} onClick={() => set('page', String(page - 1))}>
                  Previous
                </button>
                <span className="subtle">
                  {page * PAGE_SIZE + 1}–{Math.min(total, (page + 1) * PAGE_SIZE)} of {total}
                </span>
                <button
                  type="button"
                  disabled={(page + 1) * PAGE_SIZE >= total}
                  onClick={() => set('page', String(page + 1))}
                >
                  Next
                </button>
              </div>
            ) : null}
          </>
        ) : null}
      </section>
    </div>
  )
}
