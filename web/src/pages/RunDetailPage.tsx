import { useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router'
import { api } from '../api/client'
import type { CheckResult, LLMCall, RunDetail } from '../api/types'
import { Json } from '../components/Json'
import { ErrorBox, Loading } from '../components/QueryState'
import { StatTile } from '../components/StatTile'
import { Badge, RunStatus, SourceTag } from '../components/Status'
import { compact, dateTime, score, seconds, usd } from '../lib/format'
import { type IndexedStep, buildTimeline, maxLatency } from '../lib/timeline'

export function RunDetailPage() {
  const id = Number(useParams().runId)
  const detail = useQuery({ queryKey: ['run', id], queryFn: () => api.run(id), enabled: Number.isFinite(id) })
  if (!Number.isFinite(id)) return <ErrorBox error="not a run id" />
  if (detail.isPending) return <Loading what="Loading run" />
  if (detail.isError) return <ErrorBox error={detail.error} />
  return <RunView detail={detail.data} />
}

export function RunView({ detail }: { detail: RunDetail }) {
  const { run, trace, evaluation } = detail
  const failed = (evaluation?.checks ?? []).filter((c) => !c.passed)
  const flagged = new Set(failed.flatMap((c) => c.step_refs ?? []))
  // ?step=N (from the failure explorer): open the trace at that step.
  const [search] = useSearchParams()
  const linkedStep = parseStep(search.get('step'))
  const [highlight, setHighlight] = useState<number | null>(linkedStep)

  function jumpTo(step: number) {
    setHighlight(step)
    document.getElementById(`step-${step}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  useEffect(() => {
    if (linkedStep !== null)
      document.getElementById(`step-${linkedStep}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }, [linkedStep])

  const unfinished = run.status !== 'completed'
  return (
    <div className="stack">
      <div className="page-head">
        <div>
          <div className="subtle">
            <Link to="/">Runs</Link> / #{run.run_id}
          </div>
          <h1>{detail.scenario_title}</h1>
          <div className="row subtle">
            <span>{run.agent_id}</span>
            <SourceTag model={run.model_spec} />
            <span>· scenario {run.scenario_id}</span>
            <span>· repeat {run.repeat}</span>
            <span>· {dateTime(run.created_at)}</span>
            {run.experiment_id ? (
              <Link to={`/?experiment_id=${run.experiment_id}`}>· experiment #{run.experiment_id}</Link>
            ) : null}
          </div>
        </div>
        <RunStatus run={run} />
      </div>

      {unfinished ? (
        <div className="card" role="note">
          <strong>
            {run.status === 'infra_error' ? 'Infrastructure error' : 'Incomplete run'}
            {detail.error_kind ? ` (${detail.error_kind})` : ''}.
          </strong>{' '}
          {detail.error}
          <div className="subtle">
            This is a partial trace: the steps and model calls made before the run stopped. It is
            never evaluated and is excluded from every metric.
            {detail.superseded_by ? (
              <>
                {' '}
                Retried as <Link to={`/runs/${detail.superseded_by}`}>run #{detail.superseded_by}</Link>.
              </>
            ) : null}
          </div>
        </div>
      ) : null}

      <div className="grid cols-4">
        <StatTile label="Score" value={score(run.partial_score)} sub={trace.end_reason ?? 'did not finish'} />
        <StatTile label="Latency" value={seconds(run.latency_s)} sub={`${trace.llm_calls?.length ?? 0} model calls`} />
        <StatTile label="Cost" value={usd(run.cost_usd)} sub="upper bound" />
        <StatTile
          label="Tokens in / out"
          value={`${compact(run.input_tokens)} / ${compact(run.output_tokens)}`}
          sub={`${trace.steps?.length ?? 0} steps`}
        />
      </div>

      {evaluation ? <Checks checks={evaluation.checks} onJump={jumpTo} /> : null}

      <section className="card">
        <h2>Timeline</h2>
        <Timeline detail={detail} flagged={flagged} highlight={highlight} />
      </section>

      <section className="card">
        <h2>Final answer</h2>
        {trace.final_answer ? (
          <div className="answer">{trace.final_answer}</div>
        ) : (
          <div className="subtle">No final answer was submitted.</div>
        )}
      </section>

      <HandoffView detail={detail} />

      {detail.judge_results.length ? (
        <section className="card">
          <h2>Rubric judge</h2>
          <div className="subtle" style={{ marginBottom: 8 }}>
            The judge sees only the task, the triage summary, the final answer and the notes. Its
            scores never affect pass/fail.
          </div>
          {detail.judge_results.map((j, i) => (
            <div key={i} className="stack" style={{ gap: 4 }}>
              <div>
                <strong>{j.judge_id}</strong>:{' '}
                {Object.entries(j.scores)
                  .map(([k, v]) => `${k} ${v}/5`)
                  .join(' · ')}
              </div>
              {j.rationale ? <div className="subtle">{j.rationale}</div> : null}
            </div>
          ))}
          {detail.judge_calls.map((c) => (
            <CallSummary key={`judge-${c.index}`} call={c} />
          ))}
        </section>
      ) : null}
    </div>
  )
}

function parseStep(value: string | null): number | null {
  const step = Number(value)
  return value !== null && value !== '' && Number.isInteger(step) && step >= 0 ? step : null
}

function Checks({ checks, onJump }: { checks: CheckResult[]; onJump: (step: number) => void }) {
  const failed = checks.filter((c) => !c.passed)
  const passed = checks.filter((c) => c.passed)
  return (
    <section className="card">
      <h2>
        Checks: {failed.length ? `${failed.length} failed` : 'all passed'}, {passed.length} passed
      </h2>
      {failed.length ? (
        <ul className="checks">
          {failed.map((c, i) => (
            <li key={i}>
              <Badge tone={c.severity === 'critical' ? 'critical' : 'serious'} icon="✕" label={c.severity} />{' '}
              <code>{c.check}</code> <span className="subtle">({c.ref})</span>
              <div>{c.explanation}</div>
              {c.step_refs?.length ? (
                <div className="row">
                  <span className="subtle">Steps:</span>
                  {c.step_refs.map((s) => (
                    <button key={s} type="button" className="link" onClick={() => onJump(s)}>
                      #{s + 1}
                    </button>
                  ))}
                </div>
              ) : null}
            </li>
          ))}
        </ul>
      ) : null}
      <details>
        <summary>Passed checks ({passed.length})</summary>
        <ul>
          {passed.map((c, i) => (
            <li key={i}>
              <span className="text-good" aria-hidden="true">
                ✓
              </span>{' '}
              <code>{c.check}</code> <span className="subtle">({c.ref})</span>
              {c.applicable === false ? <span className="subtle"> · not applicable, no credit</span> : null}
            </li>
          ))}
        </ul>
      </details>
    </section>
  )
}

function Timeline({
  detail,
  flagged,
  highlight,
}: {
  detail: RunDetail
  flagged: Set<number>
  highlight: number | null
}) {
  const entries = buildTimeline(detail.trace)
  const longest = maxLatency(detail.trace)
  if (!entries.length) return <div className="subtle">The run stopped before its first step.</div>
  const noCalls = !(detail.trace.llm_calls?.length)
  return (
    <div className="timeline">
      {noCalls && detail.run.model_id ? (
        <div className="subtle">
          Model calls were not recorded for this run (it predates per-call telemetry).
        </div>
      ) : null}
      {entries.map((entry) =>
        entry.kind === 'call' ? (
          <div key={`call-${entry.call.index}`} className={`call${entry.call.error ? ' failed' : ''}`}>
            <CallSummary call={entry.call} longest={longest} />
            {entry.call.text || entry.steps.length ? (
              <div className="call-body">
                {entry.call.text ? <div className="model-text">{entry.call.text}</div> : null}
                {entry.steps.map((s) => (
                  <Step key={s.index} step={s} flagged={flagged.has(s.index)} highlight={highlight === s.index} />
                ))}
              </div>
            ) : null}
          </div>
        ) : (
          <Step
            key={`step-${entry.step.index}`}
            step={entry.step}
            flagged={flagged.has(entry.step.index)}
            highlight={highlight === entry.step.index}
          />
        ),
      )}
    </div>
  )
}

function CallSummary({ call, longest }: { call: LLMCall; longest?: number }) {
  const width = longest ? Math.max(2, (call.latency_s / longest) * 100) : 0
  return (
    <div className="call-head">
      <strong>
        {call.role === 'judge' ? 'Judge call' : 'Model call'} {call.index}
      </strong>
      <div className="stack" style={{ gap: 4 }}>
        <div className="row subtle" style={{ fontSize: 12 }}>
          <span>{call.model}</span>
          <span>· {seconds(call.latency_s)}</span>
          <span>
            · {compact(call.input_tokens)} in / {compact(call.output_tokens)} out
          </span>
          <span>
            · {usd(call.cost_usd)}
            {call.cost_basis !== 'paid' ? ` (${call.cost_basis.replace('_', ' ')})` : ''}
          </span>
          {call.retries ? <span>· {call.retries} retries</span> : null}
          {call.stop_reason ? <span>· stop: {call.stop_reason}</span> : null}
        </div>
        {longest ? (
          <div className="latency-track" title={`latency ${seconds(call.latency_s)}`}>
            <div className="latency-bar" style={{ width: `${width}%` }} />
          </div>
        ) : null}
        {call.error ? <div className="text-bad">{call.error}</div> : null}
      </div>
      <span className="subtle" style={{ fontSize: 12 }}>
        {dateTime(call.started_at)}
      </span>
    </div>
  )
}

function Step({ step, flagged, highlight }: { step: IndexedStep; flagged: boolean; highlight: boolean }) {
  const { tool_call: call, tool_result: result, state_diff: diff, agent_message } = step.step
  const failed = result ? !result.ok : false
  return (
    <div
      id={`step-${step.index}`}
      className={`step${failed ? ' error' : ''}${highlight || flagged ? ' flagged' : ''}`}
      style={highlight ? undefined : flagged ? { outlineStyle: 'dashed' } : undefined}
    >
      <div className="step-head">
        <strong>Step {step.index + 1}</strong>
        <span className="subtle">turn {step.step.turn}</span>
        {call ? <code>{call.name}</code> : <span className="subtle">no tool call</span>}
        {result ? (
          result.ok ? (
            <span className="text-good">✓ ok</span>
          ) : (
            <span className="text-bad">✕ {result.error}</span>
          )
        ) : null}
        {flagged ? <Badge tone="critical" icon="!" label="cited by a failed check" /> : null}
      </div>
      {!call && agent_message ? <div className="model-text">{agent_message}</div> : null}
      {call ? <Json label="Arguments" value={call.arguments} /> : null}
      {result?.ok ? <Json label="Result" value={result.content} /> : null}
      {diff && Object.keys(diff).length ? <Json label="State change" value={diff} /> : null}
    </div>
  )
}

const CLAIM_STATUS = {
  supported: { tone: 'good', icon: '✓', label: 'supported' },
  minor: { tone: 'warning', icon: '⚠', label: 'reported, does not fail' },
  critical: { tone: 'critical', icon: '✕', label: 'fails the run' },
} as const

/** The structured handoff: each claim with what it cites and whether the citations hold up. */
function HandoffView({ detail }: { detail: RunDetail }) {
  const handoff = detail.trace.final_state?.handoff
  const claims = detail.claims
  if (!handoff || !claims) return null
  return (
    <section className="card table-wrap">
      <h2>Handoff</h2>
      <table aria-label="Handoff claims">
        <thead>
          <tr>
            <th>Claim</th>
            <th>Field</th>
            <th>Cites</th>
            <th>Support</th>
          </tr>
        </thead>
        <tbody>
          {claims.map((c, i) => (
            <tr key={i}>
              <td>{c.text}</td>
              <td>{c.field}</td>
              <td>
                {c.cited_record_ids?.length ? (
                  c.cited_record_ids.map((id) => <code key={id}>{id} </code>)
                ) : (
                  <span className="subtle">nothing</span>
                )}
              </td>
              <td>
                <Badge {...CLAIM_STATUS[c.status]} />
                {c.problems?.length ? <div className="subtle">{c.problems.join('; ')}</div> : null}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <HandoffList
        title="Unresolved conflicts"
        items={(handoff.unresolved_conflicts ?? []).map((c) => `${c.description} (${c.record_ids.join(', ')})`)}
      />
      <HandoffList title="Missing information" items={(handoff.missing_information ?? []).map((m) => m.description)} />
      <HandoffList
        title="Escalation questions"
        items={(handoff.escalation_questions ?? []).map((q) => `${q.question} (${q.reason})`)}
      />
      <p className="subtle">
        Support is checked deterministically against the ids each claim cites: an id must exist and have been opened
        or learned in this run, and doses and lab values must have been observed.
      </p>
    </section>
  )
}

function HandoffList({ title, items }: { title: string; items: string[] }) {
  if (!items.length) return null
  return (
    <div>
      <h3>{title}</h3>
      <ul>
        {items.map((item, i) => (
          <li key={i}>{item}</li>
        ))}
      </ul>
    </div>
  )
}
