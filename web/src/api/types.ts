// Names for the API's response types, generated from openapi.json (npm run gen:api).
import type { components } from './schema'

type S = components['schemas']

export type Meta = S['Meta']
export type RunFacts = S['RunFacts']
export type RunPage = S['Page_RunFacts_']
export type FilterOptions = S['FilterOptions']
export type ExperimentItem = S['ExperimentItem']
export type RunDetail = S['RunDetail']
export type Trace = S['Trace']
export type TraceStep = S['TraceStep']
export type LLMCall = S['LLMCall']
export type CheckResult = S['CheckResult']
export type Overview = S['Overview']
export type GroupStats = S['GroupStats']
export type RunSetStats = S['RunSetStats']
export type ModelComparison = S['ModelComparison']
export type ScenarioComparison = S['ScenarioComparison']
export type RegressionReport = S['RegressionReport']
export type RegressionRow = S['RegressionRow']
