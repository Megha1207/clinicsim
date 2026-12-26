// What the Compare and Regressions pages show before the visitor picks anything.
import type { ExperimentItem } from '../api/types'

/** `demo/...` models are simulated (seed data); everything else is a real model. */
export function isSimulatedModel(model: string): boolean {
  return model.startsWith('demo/')
}

/** Two models to compare first: real ones before simulated ones. */
export function defaultComparison(models: string[]): [string, string] | null {
  const ordered = [
    ...models.filter((m) => !isSimulatedModel(m)),
    ...models.filter(isSimulatedModel),
  ]
  return ordered.length >= 2 ? [ordered[0], ordered[1]] : null
}

/** The newest two experiments with the same agents (older one first): regressions need
 *  the same agents on both sides, e.g. the two simulated "[demo]" experiments. */
export function defaultRegression(experiments: ExperimentItem[]): [number, number] | null {
  const newestFirst = [...experiments].sort((a, b) => b.id - a.id)
  for (let i = 0; i < newestFirst.length; i++) {
    const head = newestFirst[i]
    const base = newestFirst
      .slice(i + 1)
      .find((x) => [...x.agents].sort().join() === [...head.agents].sort().join())
    if (base) return [base.id, head.id]
  }
  return null
}
