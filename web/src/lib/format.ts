// Display formatting. Every function accepts null/undefined and says why a value is missing.

export function pct(value: number | null | undefined): string {
  return value === null || value === undefined ? 'n/a' : `${Math.round(value * 100)}%`
}

export function score(value: number | null | undefined): string {
  return value === null || value === undefined ? 'n/a' : value.toFixed(2)
}

/** Costs are upper bounds; null means the model's price is unknown. */
export function usd(value: number | null | undefined): string {
  if (value === null || value === undefined) return 'unknown'
  if (value === 0) return '$0'
  if (Math.abs(value) < 0.01) return `$${value.toFixed(4)}`
  return `$${value.toFixed(2)}`
}

export function seconds(value: number | null | undefined): string {
  if (value === null || value === undefined) return 'n/a'
  if (value < 1) return `${Math.round(value * 1000)} ms`
  if (value < 60) return `${value.toFixed(1)} s`
  const minutes = Math.floor(value / 60)
  return `${minutes}m ${Math.round(value - minutes * 60)}s`
}

/** 1,284 / 12.9K / 1.2M */
export function compact(value: number | null | undefined): string {
  if (value === null || value === undefined) return 'n/a'
  if (Math.abs(value) < 10_000) return value.toLocaleString('en-US')
  if (Math.abs(value) < 1_000_000) return `${(value / 1000).toFixed(1).replace(/\.0$/, '')}K`
  return `${(value / 1_000_000).toFixed(1).replace(/\.0$/, '')}M`
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return 'n/a'
  const date = new Date(iso)
  return date.toLocaleString('en-US', {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

/** A signed delta, e.g. "+33%" or "-0.25". */
export function delta(value: number | null | undefined, asPct = false): string {
  if (value === null || value === undefined) return 'n/a'
  const sign = value > 0 ? '+' : value < 0 ? '−' : '±'
  const magnitude = Math.abs(value)
  return asPct ? `${sign}${Math.round(magnitude * 100)}%` : `${sign}${magnitude.toFixed(2)}`
}
