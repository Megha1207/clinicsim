import { describe, expect, it } from 'vitest'
import { agentLabel, fixed, reportPct, reportScore } from './report'

// Expected strings are Python's own output for the same values.
describe('report formatting', () => {
  it.each([
    [0.125, '12%', '0.12'],
    [0.375, '38%', '0.38'],
    [0.625, '62%', '0.62'],
    [0.005, '0%', '0.01'],
    [0.015, '2%', '0.01'],
    [0.6666, '67%', '0.67'],
    [1 / 3, '33%', '0.33'],
    [0.145, '14%', '0.14'],
    [0.285, '28%', '0.28'],
    [1, '100%', '1.00'],
    [0, '0%', '0.00'],
  ])('%s → %s and %s, as Python formats it', (value, pct, score) => {
    expect(reportPct(value)).toBe(pct)
    expect(reportScore(value)).toBe(score)
  })

  it('rounds integer ties to even', () => {
    expect(fixed(2.5, 0)).toBe('2')
    expect(fixed(3.5, 0)).toBe('4')
    expect(fixed(12.5, 0)).toBe('12')
  })

  it('says n/a for missing values', () => {
    expect(reportPct(null)).toBe('n/a')
    expect(reportScore(undefined)).toBe('n/a')
  })

  it('labels $0 agents like the report', () => {
    expect(agentLabel('a:m', { 'a:m': 'free tier' })).toBe('a:m (free tier)')
    expect(agentLabel('b:m', {})).toBe('b:m')
  })
})
