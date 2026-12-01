import { describe, expect, it } from 'vitest'
import { compact, delta, pct, seconds, usd } from './format'

describe('format', () => {
  it('formats percentages and missing values', () => {
    expect(pct(0.6667)).toBe('67%')
    expect(pct(null)).toBe('n/a')
  })
  it('never shows an unknown cost as free', () => {
    expect(usd(null)).toBe('unknown')
    expect(usd(0)).toBe('$0')
    expect(usd(0.0042)).toBe('$0.0042')
    expect(usd(1.5)).toBe('$1.50')
  })
  it('formats durations', () => {
    expect(seconds(0.25)).toBe('250 ms')
    expect(seconds(12.34)).toBe('12.3 s')
    expect(seconds(125)).toBe('2m 5s')
  })
  it('compacts large numbers', () => {
    expect(compact(1284)).toBe('1,284')
    expect(compact(12_900)).toBe('12.9K')
    expect(compact(1_200_000)).toBe('1.2M')
  })
  it('signs deltas', () => {
    expect(delta(-0.3333, true)).toBe('−33%')
    expect(delta(0.25)).toBe('+0.25')
    expect(delta(0)).toBe('±0.00')
  })
})
