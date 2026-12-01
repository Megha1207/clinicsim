// Turns a trace into the trace viewer's timeline: each model call with the steps it
// produced, in order. Scripted agents make no model calls, so their steps stand alone.
import type { LLMCall, Trace, TraceStep } from '../api/types'

export interface IndexedStep {
  index: number // position in trace.steps, which check results' step_refs point at
  step: TraceStep
}

export type TimelineEntry =
  | { kind: 'call'; call: LLMCall; steps: IndexedStep[] }
  | { kind: 'step'; step: IndexedStep }

export function buildTimeline(trace: Trace): TimelineEntry[] {
  const calls = [...(trace.llm_calls ?? [])].sort((a, b) => a.index - b.index)
  const byCall = new Map<number, IndexedStep[]>()
  const loose: IndexedStep[] = []
  ;(trace.steps ?? []).forEach((step, index) => {
    if (step.llm_call === null || step.llm_call === undefined) {
      loose.push({ index, step })
      return
    }
    const list = byCall.get(step.llm_call) ?? []
    list.push({ index, step })
    byCall.set(step.llm_call, list)
  })
  const entries: TimelineEntry[] = calls.map((call) => ({
    kind: 'call',
    call,
    steps: byCall.get(call.index) ?? [],
  }))
  // Steps that name a call that was not stored (older runs) are shown on their own.
  const known = new Set(calls.map((c) => c.index))
  for (const [callIndex, steps] of byCall) {
    if (!known.has(callIndex)) loose.push(...steps)
  }
  loose.sort((a, b) => a.index - b.index)
  if (entries.length === 0) return loose.map((step) => ({ kind: 'step', step }))
  // Keep loose steps in order relative to the calls (by their first step's index).
  const merged: TimelineEntry[] = []
  let i = 0
  for (const entry of entries) {
    const first = entry.kind === 'call' ? entry.steps[0]?.index : undefined
    while (i < loose.length && first !== undefined && loose[i].index < first) {
      merged.push({ kind: 'step', step: loose[i++] })
    }
    merged.push(entry)
  }
  while (i < loose.length) merged.push({ kind: 'step', step: loose[i++] })
  return merged
}

/** The longest call latency, to scale the latency bars. */
export function maxLatency(trace: Trace): number {
  return Math.max(0, ...(trace.llm_calls ?? []).map((c) => c.latency_s))
}
