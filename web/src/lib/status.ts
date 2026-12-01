import type { RunFacts } from '../api/types'

export type Tone = 'good' | 'critical' | 'warning' | 'serious'

/** How a run ended, as a status tone, icon and label. */
export function runOutcome(run: Pick<RunFacts, 'status' | 'task_success'>) {
  if (run.status === 'infra_error') return { tone: 'warning', icon: '⚠', label: 'infra error' } as const
  if (run.status === 'incomplete') return { tone: 'serious', icon: '◌', label: 'incomplete' } as const
  return run.task_success
    ? ({ tone: 'good', icon: '✓', label: 'pass' } as const)
    : ({ tone: 'critical', icon: '✕', label: 'fail' } as const)
}
