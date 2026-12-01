import { describe, expect, it } from 'vitest'
import { call, runDetail } from '../test/fixtures'
import { buildTimeline, maxLatency } from './timeline'

describe('buildTimeline', () => {
  it('groups steps under the call that produced them', () => {
    const trace = runDetail().trace
    const entries = buildTimeline(trace)
    expect(entries.map((e) => e.kind)).toEqual(['call', 'call'])
    expect(entries[0].kind === 'call' && entries[0].steps.map((s) => s.index)).toEqual([0])
    expect(entries[1].kind === 'call' && entries[1].steps.map((s) => s.index)).toEqual([1])
  })

  it('keeps calls that produced no step, like a failed or stuck call', () => {
    const base = runDetail().trace
    const trace = { ...base, llm_calls: [...(base.llm_calls ?? []), call(3, { error: 'no response' })] }
    const entries = buildTimeline(trace)
    expect(entries).toHaveLength(3)
    expect(entries[2].kind === 'call' && entries[2].steps).toEqual([])
  })

  it('shows steps on their own when no calls were recorded', () => {
    const base = runDetail().trace
    const trace = {
      ...base,
      llm_calls: [],
      steps: (base.steps ?? []).map((s) => ({ ...s, llm_call: null })),
    }
    expect(buildTimeline(trace).map((e) => e.kind)).toEqual(['step', 'step'])
  })

  it('scales latency bars to the slowest call', () => {
    expect(maxLatency(runDetail().trace)).toBe(4)
  })
})
