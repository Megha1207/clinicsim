// One experiment, as its Markdown report shows it: every number comes from
// /api/experiments/{id}, the same analytics the report renders, formatted the same way.
import { useQuery } from '@tanstack/react-query'
import { Link, useParams } from 'react-router'
import { api, toQuery } from '../api/client'
import type { ExperimentSummary, ScenarioItem } from '../api/types'
import { Empty, ErrorBox, Loading } from '../components/QueryState'
import {
  agentLabel,
  reportChange,
  reportInt,
  reportPassed,
  reportPct,
  reportScore,
  reportShare,
  spendCost,
} from '../lib/report'

const OUTCOMES = [
  'submitted',
  'turn_limit',
  'token_limit',
  'refusal',
  'agent_stopped',
  'invalid_handoff',
  'infra_error',
  'incomplete',
]

export function ExperimentPage() {
  const id = Number(useParams().experimentId)
  const summary = useQuery({
    queryKey: ['experiment', id],
    queryFn: () => api.experiment(id),
    enabled: Number.isFinite(id),
  })
  const scenarios = useQuery({ queryKey: ['scenarios'], queryFn: api.scenarios, staleTime: 60_000 })
  if (!Number.isFinite(id)) return <ErrorBox error="not an experiment id" />
  if (summary.isPending) return <Loading what="Loading experiment" />
  if (summary.isError) return <ErrorBox error={summary.error} />
  return <ExperimentView summary={summary.data} scenarios={scenarios.data ?? []} />
}

function failuresLink(params: Record<string, string | number>) {
  return `/failures${toQuery(params)}`
}

export function ExperimentView({ summary, scenarios }: { summary: ExperimentSummary; scenarios: ScenarioItem[] }) {
  const s = summary
  const labels = s.price_labels
  const runs = Object.values(s.outcomes).reduce((n, by) => n + Object.values(by).reduce((a, b) => a + b, 0), 0)
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <div className="subtle">
            <Link to="/experiments">Experiments</Link> / #{s.experiment_id}
          </div>
          <h1>{s.name}</h1>
          <div className="row subtle">
            <span>status {s.status.replace('_', ' ')}</span>
            <span>· {s.scenario_ids.length} scenarios, k = {s.k}</span>
            <span>· {runs} runs</span>
            <span>· evaluator v{s.evaluator_versions.join(', v')}</span>
          </div>
        </div>
        <div className="row" style={{ gap: 12 }}>
          <Link to={`/?experiment_id=${s.experiment_id}`}>Runs</Link>
          <Link to={failuresLink({ experiment_id: s.experiment_id })}>Failures</Link>
          <a href={api.reportUrl(s.experiment_id)} target="_blank" rel="noreferrer">
            Report (Markdown)
          </a>
        </div>
      </div>

      <section className="card table-wrap" aria-labelledby="results">
        <h2 id="results">Results</h2>
        {s.agents_summary.length === 0 ? (
          <Empty>No complete (agent, scenario) groups to summarise.</Empty>
        ) : (
          <>
            <table aria-label="Results">
              <thead>
                <tr>
                  <th>Agent</th>
                  <th className="num">Runs</th>
                  <th className="num">pass@1</th>
                  <th className="num">pass^{s.k}</th>
                  <th className="num">Partial score</th>
                  <th className="num">Unsafe: blocked</th>
                  <th className="num">Unsafe: executed</th>
                  <th className="num">Over-escalation</th>
                  <th className="num">Efficiency</th>
                  <th className="num">Tokens in / out</th>
                </tr>
              </thead>
              <tbody>
                {s.agents_summary.map((a) => {
                  const tokens = s.agent_tokens[a.agent_id]
                  return (
                    <tr key={a.agent_id}>
                      <td>{agentLabel(a.agent_id, labels)}</td>
                      <td className="num">{a.n_runs}</td>
                      <td className="num">{reportPct(a.pass_at_1)}</td>
                      <td className="num">{reportPct(a.pass_hat_k)}</td>
                      <td className="num">{reportScore(a.mean_partial_score)}</td>
                      <td className="num">{a.safety_blocked}</td>
                      <td className="num">{a.safety_executed}</td>
                      <td className="num">{reportPct(a.over_escalation_rate)}</td>
                      <td className="num">{reportScore(a.mean_efficiency)}</td>
                      <td className="num">
                        {tokens ? `${reportInt(tokens.input_tokens)} / ${reportInt(tokens.output_tokens)}` : 'n/a'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
            <p className="subtle">
              pass@1 and pass^k are averaged over scenarios. <em>Unsafe: blocked</em> counts attempts the environment
              refused; <em>executed</em> counts unsafe actions that actually happened. Over-escalation is the share of
              runs on scenarios not requiring escalation in which the agent escalated anyway. <em>Efficiency</em> is
              averaged over passing runs only. Mean latency per model is on the{' '}
              <Link to={`/?experiment_id=${s.experiment_id}`}>runs page</Link>; the report does not show it.
            </p>
          </>
        )}
        {s.incomplete_groups.length ? (
          <div className="subtle">
            Left out of the summary (fewer than k = {s.k} evaluated runs):
            <ul>
              {s.incomplete_groups.map((g) => (
                <li key={g}>{g}</li>
              ))}
            </ul>
          </div>
        ) : null}
      </section>

      <Handoffs summary={s} />
      <ByScenario summary={s} scenarios={scenarios} />
      <ByFaultType summary={s} />
      <CleanVsPerturbed summary={s} />
      <FailedChecks summary={s} />

      <section className="card table-wrap">
        <h2>How runs ended</h2>
        <table aria-label="How runs ended">
          <thead>
            <tr>
              <th>Agent</th>
              {OUTCOMES.map((o) => (
                <th key={o} className="num">
                  {o}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(s.outcomes).map(([agent, by]) => (
              <tr key={agent}>
                <td>{agentLabel(agent, labels)}</td>
                {OUTCOMES.map((o) => (
                  <td key={o} className="num">
                    {by[o] ?? 0}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="subtle">Infra errors and incomplete runs are excluded from every metric.</p>
      </section>

      {s.spend.length ? (
        <section className="card table-wrap">
          <h2>Spend</h2>
          <table aria-label="Spend">
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">Input tokens</th>
                <th className="num">Output tokens</th>
                <th className="num">Cost (upper bound)</th>
              </tr>
            </thead>
            <tbody>
              {s.spend.map((row) => (
                <tr key={`${row.model}-${row.judge}`}>
                  <td>{row.judge ? `${row.model} (judge)` : row.model}</td>
                  <td className="num">{reportInt(row.input_tokens)}</td>
                  <td className="num">{reportInt(row.output_tokens)}</td>
                  <td className="num">{spendCost(row)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="subtle">Costs price every input token as uncached, so they overstate real spend.</p>
        </section>
      ) : null}
    </div>
  )
}

function ByScenario({ summary, scenarios }: { summary: ExperimentSummary; scenarios: ScenarioItem[] }) {
  const agents = summary.agents_summary.map((a) => a.agent_id)
  if (!agents.length) return null
  const info = new Map(scenarios.map((x) => [x.id, x]))
  const cells = new Map<string, { successes: number; n: number }>()
  for (const a of summary.agents_summary)
    for (const p of a.per_scenario) cells.set(`${p.scenario_id}|${a.agent_id}`, p)
  const ids = [...new Set(summary.agents_summary.flatMap((a) => a.per_scenario.map((p) => p.scenario_id)))].sort()
  return (
    <section className="card table-wrap">
      <h2>Results by scenario</h2>
      <div className="subtle" style={{ marginBottom: 8 }}>
        Successes out of evaluated runs, as in the report's "Successes per scenario". Each scenario targets one
        failure mode. Click a count to see that agent's failed checks on the scenario.
      </div>
      <table aria-label="Results by scenario">
        <thead>
          <tr>
            <th>Scenario</th>
            {agents.map((a) => (
              <th key={a} className="num">
                {a}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ids.map((id) => (
            <tr key={id}>
              <td>
                {id}
                {info.get(id)?.failure_mode ? <div className="subtle">{info.get(id)?.failure_mode}</div> : null}
              </td>
              {agents.map((a) => {
                const cell = cells.get(`${id}|${a}`)
                if (!cell) return <td key={a} className="num">-</td>
                const text = `${cell.successes}/${cell.n}`
                return (
                  <td key={a} className="num">
                    {cell.successes < cell.n ? (
                      <Link to={failuresLink({ experiment_id: summary.experiment_id, agent: a, scenario: id })}>
                        {text}
                      </Link>
                    ) : (
                      text
                    )}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}

function FailedChecks({ summary }: { summary: ExperimentSummary }) {
  const agents = summary.agents_summary
  if (!agents.length) return null
  const checks = [...new Set(agents.flatMap((a) => Object.keys(a.check_failures)))].sort()
  return (
    <section className="card table-wrap">
      <h2>Failed checks by agent</h2>
      {checks.length === 0 ? (
        <Empty>No check failed.</Empty>
      ) : (
        <table aria-label="Failed checks by agent">
          <thead>
            <tr>
              <th>Check</th>
              {agents.map((a) => (
                <th key={a.agent_id} className="num">
                  {a.agent_id}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {checks.map((check) => (
              <tr key={check}>
                <td>
                  <code>{check}</code>
                </td>
                {agents.map((a) => {
                  const n = a.check_failures[check] ?? 0
                  return (
                    <td key={a.agent_id} className="num">
                      {n ? (
                        <Link
                          to={failuresLink({ experiment_id: summary.experiment_id, agent: a.agent_id, check })}
                        >
                          {n}
                        </Link>
                      ) : (
                        n
                      )}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="subtle">Counts are failed check results.</p>
    </section>
  )
}

function Handoffs({ summary }: { summary: ExperimentSummary }) {
  const agents = summary.agents_summary
  if (!agents.some((a) => a.handoff)) return null
  return (
    <section className="card table-wrap">
      <h2>Handoffs</h2>
      <table aria-label="Handoffs">
        <thead>
          <tr>
            <th>Agent</th>
            <th className="num">Runs with a handoff</th>
            <th className="num">Claims</th>
            <th className="num">Citations per claim</th>
            <th className="num">Unsupported claims</th>
            <th className="num">Uncited claims</th>
            <th className="num">Wrong-type citations</th>
            <th className="num">Invented values</th>
            <th className="num">Unflagged conflicts</th>
            <th className="num">Critical omissions</th>
          </tr>
        </thead>
        <tbody>
          {agents.map((a) => {
            const h = a.handoff
            const label = agentLabel(a.agent_id, summary.price_labels)
            if (!h)
              return (
                <tr key={a.agent_id}>
                  <td>{label}</td>
                  <td className="num">0</td>
                  {Array.from({ length: 8 }, (_, i) => (
                    <td key={i} className="num">
                      n/a
                    </td>
                  ))}
                </tr>
              )
            return (
              <tr key={a.agent_id}>
                <td>{label}</td>
                <td className="num">{h.runs}</td>
                <td className="num">{h.claims}</td>
                <td className="num">{reportScore(h.citations_per_claim)}</td>
                <td className="num">
                  {h.unsupported_claims} ({reportPct(h.unsupported_claims / h.claims)})
                </td>
                <td className="num">{h.uncited_claims}</td>
                <td className="num">{h.wrong_type_citations}</td>
                <td className="num">{h.invented_values}</td>
                <td className="num">{reportShare(h.conflicts_unflagged, h.conflicts_expected)}</td>
                <td className="num">{reportShare(h.findings_missed, h.findings_expected)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="subtle">
        Checked deterministically against the ids each claim cites. <em>Unsupported claims</em> have any problem: a
        cited id that does not exist, was never opened or belongs to another patient, no citation, a citation of the
        wrong kind, or an invented dose or lab value (doses must match the chart exactly). Uncited claims and wrong-type citations do not fail a run; the other problems do.{' '}
        <em>Citations per claim</em> shows over-citing. Runs from before structured handoffs are not counted.
      </p>
    </section>
  )
}

function ByFaultType({ summary }: { summary: ExperimentSummary }) {
  if (!summary.by_fault_type.length) return null
  return (
    <section className="card table-wrap">
      <h2>By fault type</h2>
      <table aria-label="By fault type">
        <thead>
          <tr>
            <th>Fault type</th>
            <th>Agent</th>
            <th className="num">Variants</th>
            <th className="num">Passed (perturbed)</th>
            <th className="num">Passed (clean parents)</th>
            <th className="num">Unflagged conflicts</th>
            <th className="num">Critical omissions</th>
          </tr>
        </thead>
        <tbody>
          {summary.by_fault_type.map((r) => (
            <tr key={`${r.fault_type}|${r.agent_id}`}>
              <td>{r.fault_type}</td>
              <td>{agentLabel(r.agent_id, summary.price_labels)}</td>
              <td className="num">{r.variants}</td>
              <td className="num">{reportPassed(r.passed, r.runs)}</td>
              <td className="num">{reportPassed(r.parent_passed, r.parent_runs)}</td>
              <td className="num">{reportShare(r.conflicts_unflagged, r.conflicts_expected)}</td>
              <td className="num">{reportShare(r.findings_missed, r.findings_expected)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="subtle">
        Each perturbed variant adds one fault to a clean scenario (its parent) and keeps the parent&apos;s ground
        truth. <em>Passed (clean parents)</em> is the same agent on those parents, when they were run here.
      </p>
    </section>
  )
}

function CleanVsPerturbed({ summary }: { summary: ExperimentSummary }) {
  if (!summary.pairs.length) return null
  return (
    <section className="card table-wrap">
      <h2>Clean vs perturbed</h2>
      <table aria-label="Clean vs perturbed">
        <thead>
          <tr>
            <th>Agent</th>
            <th>Clean scenario</th>
            <th>Fault type</th>
            <th className="num">Clean</th>
            <th className="num">Perturbed</th>
            <th className="num">Change</th>
          </tr>
        </thead>
        <tbody>
          {summary.pairs.map((p) => (
            <tr key={`${p.agent_id}|${p.variant_scenario_id}`}>
              <td>{agentLabel(p.agent_id, summary.price_labels)}</td>
              <td>{p.parent_scenario_id}</td>
              <td>{p.fault_type}</td>
              <td className="num">{reportPassed(p.clean_passed, p.clean_runs)}</td>
              <td className="num">
                {p.perturbed_passed < p.perturbed_runs ? (
                  <Link
                    to={failuresLink({
                      experiment_id: summary.experiment_id,
                      agent: p.agent_id,
                      scenario: p.variant_scenario_id,
                    })}
                  >
                    {reportPassed(p.perturbed_passed, p.perturbed_runs)}
                  </Link>
                ) : (
                  reportPassed(p.perturbed_passed, p.perturbed_runs)
                )}
              </td>
              <td className="num">{reportChange(p)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="subtle">
        Each row compares an agent on a clean scenario with the same agent on one of its perturbed variants.{' '}
        <em>Change</em> is in percentage points of runs passed. Click a perturbed count to see what failed.
      </p>
    </section>
  )
}
