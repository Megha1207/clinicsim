// Status always shows an icon and a label next to its color, never color alone.
import type { RunFacts } from '../api/types'
import { type Tone, runOutcome } from '../lib/status'

export function Badge({ tone, icon, label }: { tone: Tone; icon: string; label: string }) {
  return (
    <span className="badge">
      <span className={`dot ${tone}`} aria-hidden="true" />
      <span aria-hidden="true">{icon}</span>
      {label}
    </span>
  )
}

export function RunStatus({ run }: { run: Pick<RunFacts, 'status' | 'task_success'> }) {
  return <Badge {...runOutcome(run)} />
}

export function ChangeBadge({ change }: { change: string }) {
  switch (change) {
    case 'regressed':
      return <Badge tone="critical" icon="▼" label="regressed" />
    case 'improved':
      return <Badge tone="good" icon="▲" label="improved" />
    case 'no_data':
      return <Badge tone="warning" icon="⚠" label="no data" />
    case 'new':
      return <span className="tag">new</span>
    case 'missing':
      return <span className="tag">missing</span>
    default:
      return <span className="tag">unchanged</span>
  }
}

/** "[demo]" and "[real]" experiments, and demo/ models, are labelled where they appear. */
export function SourceTag({ name, model }: { name?: string | null; model?: string | null }) {
  if (name?.startsWith('[demo]') || model?.startsWith('demo/'))
    return <span className="tag" title="Simulated model: latency, tokens and prices are made up">simulated</span>
  if (name?.startsWith('[real]'))
    return <span className="tag" title="Real model run, imported as seed data">real</span>
  return null
}
