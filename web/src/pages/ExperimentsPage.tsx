import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router'
import { api } from '../api/client'
import { Empty, ErrorBox, Loading } from '../components/QueryState'
import { Badge, SourceTag } from '../components/Status'
import { dateTime } from '../lib/format'

function StatusCell({ status, reason }: { status: string; reason?: string | null }) {
  const badge =
    status === 'completed' ? (
      <Badge tone="good" icon="✓" label="completed" />
    ) : status === 'running' ? (
      <span className="tag">running</span>
    ) : (
      <Badge tone="warning" icon="⚠" label={status.replace('_', ' ')} />
    )
  return (
    <span title={reason ?? undefined}>
      {badge}
      {reason ? <div className="subtle" style={{ fontSize: 12, maxWidth: 360 }}>{reason}</div> : null}
    </span>
  )
}

export function ExperimentsPage() {
  const experiments = useQuery({ queryKey: ['experiments'], queryFn: api.experiments })
  if (experiments.isPending) return <Loading what="Loading experiments" />
  if (experiments.isError) return <ErrorBox error={experiments.error} />
  const list = experiments.data
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <h1>Experiments</h1>
          <div className="subtle">Each experiment runs every agent on every scenario k times.</div>
        </div>
      </div>
      {list.length === 0 ? (
        <Empty>
          No experiments yet. Run <code>clinicsim experiment</code>, or <code>clinicsim seed</code> for
          demo data.
        </Empty>
      ) : (
        <section className="card table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Name</th>
                <th>Status</th>
                <th>Agents</th>
                <th className="num">Scenarios × k</th>
                <th className="num">Runs</th>
                <th>Started</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {list.map((x, i) => {
                const previous = list[i + 1]
                return (
                  <tr key={x.id}>
                    <td>{x.id}</td>
                    <td>
                      <Link to={`/experiments/${x.id}`}>{x.name}</Link> <SourceTag name={x.name} />
                    </td>
                    <td>
                      <StatusCell status={x.status} reason={x.stop_reason} />
                    </td>
                    <td style={{ maxWidth: 320 }}>{x.agents.join(', ')}</td>
                    <td className="num">
                      {x.scenario_count} × {x.k}
                    </td>
                    <td className="num">{x.run_count}</td>
                    <td>{dateTime(x.created_at)}</td>
                    <td>
                      <div className="row" style={{ gap: 10 }}>
                        <Link to={`/?experiment_id=${x.id}`}>Runs</Link>
                        <a href={api.reportUrl(x.id)} target="_blank" rel="noreferrer">
                          Report
                        </a>
                        {previous ? (
                          <Link to={`/regressions?a_experiment_id=${previous.id}&b_experiment_id=${x.id}`}>
                            vs #{previous.id}
                          </Link>
                        ) : null}
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </section>
      )}
    </div>
  )
}
