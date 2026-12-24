import type { SpendRow } from '../api/types'

// Formatting that matches the Markdown report (clinicsim/runner/report.py) character for
// character, so a number on the experiment page reads exactly as it does in the report.
//
// Python's format() rounds an exact tie to even (f"{0.125:.0%}" is "12%"), while JavaScript's
// toFixed() rounds it up ("13%"). Outside exact ties both round the exact binary value the
// same way, so only ties need care. A tie is decided on the exact decimal expansion of the
// double (0.005 is slightly above 0.005, so it is not a tie and rounds up in both).

/** Python's f"{value:.{digits}f}". */
export function fixed(value: number, digits: number): string {
  if (!Number.isFinite(value)) return String(value)
  // toPrecision(100) is the exact decimal value of any double in the range shown here. The
  // limit has been 100 since ES2018; the lint rule still assumes the old limit of 21.
  // oxlint-disable-next-line number-arg-out-of-range
  const [whole, frac = ''] = Math.abs(value).toPrecision(100).split('.')
  const tail = frac.slice(digits)
  const kept = digits ? frac.slice(0, digits) : whole
  if (/^50*$/.test(tail) && Number(kept.at(-1)) % 2 === 0) {
    const truncated = digits ? `${whole}.${kept}` : whole
    return `${value < 0 && Number(truncated) !== 0 ? '-' : ''}${truncated}`
  }
  return value.toFixed(digits)
}

/** The report's percentages: f"{value:.0%}" (CPython multiplies by 100 first), or "n/a". */
export function reportPct(value: number | null | undefined): string {
  return value === null || value === undefined ? 'n/a' : `${fixed(value * 100, 0)}%`
}

/** The report's scores: f"{value:.2f}", or "n/a". */
export function reportScore(value: number | null | undefined): string {
  return value === null || value === undefined ? 'n/a' : fixed(value, 2)
}

/** The report's counts: f"{value:,}". */
export function reportInt(value: number): string {
  return value.toLocaleString('en-US')
}

/** The report's `3/4` share; `-` when there is nothing to count. */
export function reportShare(part: number, whole: number): string {
  return whole ? `${part}/${whole}` : '-'
}

/** The report's `3/4 (75%)`; `not run` without runs. */
export function reportPassed(passed: number, runs: number): string {
  return runs ? `${passed}/${runs} (${reportPct(passed / runs)})` : 'not run'
}

/** The report's change in pass rate from clean to perturbed, in percentage points:
 * f"{x:+.0f} pp" over the same expression as the report, with `0 pp` for no change. */
export function reportChange(p: {
  clean_passed: number
  clean_runs: number
  perturbed_passed: number
  perturbed_runs: number
}): string {
  const shown = fixed((p.perturbed_passed / p.perturbed_runs - p.clean_passed / p.clean_runs) * 100, 0)
  if (shown === '0' || shown === '-0') return '0 pp'
  return `${shown.startsWith('-') ? '' : '+'}${shown} pp`
}

/** The report's agent label: the agent id, with "(free tier)" or "(local)" when it ran at $0. */
export function agentLabel(agent: string, priceLabels: Record<string, string>): string {
  const label = priceLabels[agent]
  return label ? `${agent} (${label})` : agent
}

/** f"${value:,.2f}" */
function dollars(value: number): string {
  const [whole, cents] = fixed(value, 2).split('.')
  return `$${Number(whole).toLocaleString('en-US')}.${cents}`
}

/** The report's cost cell. */
export function spendCost(row: SpendRow): string {
  switch (row.basis) {
    case 'unknown':
      return 'price unknown'
    case 'local':
      return '$0.00 (local)'
    case 'simulated':
      return `${dollars(row.cost_usd ?? 0)} (simulated; demo data)`
    case 'free_tier':
      return `$0.00 (free tier; if billing is enabled: ${
        row.if_billed_usd === null || row.if_billed_usd === undefined ? 'unknown' : dollars(row.if_billed_usd)
      })`
    default:
      return row.cost_usd === null || row.cost_usd === undefined ? 'price unknown' : dollars(row.cost_usd)
  }
}
