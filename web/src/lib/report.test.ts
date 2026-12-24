import { describe, expect, it } from 'vitest'
import { agentLabel, fixed, reportChange, reportPassed, reportPct, reportScore, reportShare } from './report'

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

  it.each([
    [2, 2, 0, 2, '-100 pp'],
    [1, 2, 1, 2, '0 pp'],
    [1, 8, 2, 8, '+12 pp'], // a tie: Python rounds 12.5 to even
    [3, 8, 2, 8, '-12 pp'],
    [0, 3, 1, 3, '+33 pp'],
    [2, 3, 1, 2, '-17 pp'],
    [5, 8, 1, 2, '-12 pp'],
  ])('change from %s/%s to %s/%s is %s', (cp, cr, pp, pr, shown) => {
    expect(reportChange({ clean_passed: cp, clean_runs: cr, perturbed_passed: pp, perturbed_runs: pr })).toBe(shown)
  })

  it('formats shares and pass counts like the report', () => {
    expect(reportShare(2, 4)).toBe('2/4')
    expect(reportShare(0, 0)).toBe('-')
    expect(reportPassed(1, 8)).toBe('1/8 (12%)')
    expect(reportPassed(0, 0)).toBe('not run')
  })

  it('labels $0 agents like the report', () => {
    expect(agentLabel('a:m', { 'a:m': 'free tier' })).toBe('a:m (free tier)')
    expect(agentLabel('b:m', {})).toBe('b:m')
  })
})
