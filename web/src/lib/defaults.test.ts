import { describe, expect, it } from 'vitest'
import type { ExperimentItem } from '../api/types'
import { defaultComparison, defaultRegression, isSimulatedModel } from './defaults'

function exp(id: number, agents: string[]): ExperimentItem {
  return {
    id,
    name: `e${id}`,
    status: 'completed',
    stop_reason: null,
    k: 1,
    agents,
    scenario_count: 20,
    run_count: 20,
    judge_id: null,
    created_at: '2026-12-01T00:00:00Z',
    heartbeat_at: null,
  }
}

describe('defaults', () => {
  it('compares real models first', () => {
    const models = ['demo/atlas-large', 'demo/swift-mini', 'gemini/gemini-3.5-flash-lite', 'gemini/gemini-3.8-flash']
    expect(defaultComparison(models)).toEqual(['gemini/gemini-3.5-flash-lite', 'gemini/gemini-3.8-flash'])
    expect(isSimulatedModel('demo/swift-mini')).toBe(true)
  })

  it('falls back to simulated models when only one real model exists', () => {
    expect(defaultComparison(['demo/a', 'demo/b', 'gemini/x'])).toEqual(['gemini/x', 'demo/a'])
    expect(defaultComparison(['gemini/x'])).toBeNull()
  })

  it('pairs the newest experiments that ran the same agents', () => {
    const demo = ['tool_using:atlas-large', 'tool_using:swift-mini']
    const list = [exp(1, ['tool_using:lite']), exp(4, demo), exp(5, demo), exp(6, ['tool_using:flash'])]
    expect(defaultRegression(list)).toEqual([4, 5])
    expect(defaultRegression([exp(1, ['a']), exp(2, ['b'])])).toBeNull()
  })
})
