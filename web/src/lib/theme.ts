// The chart palette's current values, read from the CSS tokens in styles.css.
import { useEffect, useState } from 'react'

export interface ThemeColors {
  series1: string
  series2: string
  text2: string
  muted: string
  grid: string
  axis: string
}

function readColors(): ThemeColors {
  const style = getComputedStyle(document.documentElement)
  const get = (name: string, fallback: string) => style.getPropertyValue(name).trim() || fallback
  return {
    series1: get('--series-1', '#2a78d6'),
    series2: get('--series-2', '#eb6834'),
    text2: get('--text-2', '#52514e'),
    muted: get('--muted', '#6f6d68'),
    grid: get('--grid', '#e1e0d9'),
    axis: get('--axis', '#c3c2b7'),
  }
}

/** The palette's current values; re-read when the color scheme changes. */
export function useThemeColors(): ThemeColors {
  const [colors, setColors] = useState(readColors)
  useEffect(() => {
    const media = window.matchMedia?.('(prefers-color-scheme: dark)')
    const update = () => setColors(readColors())
    media?.addEventListener?.('change', update)
    return () => media?.removeEventListener?.('change', update)
  }, [])
  return colors
}
