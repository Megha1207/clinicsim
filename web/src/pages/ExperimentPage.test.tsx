// The experiment page shows exactly the report's numbers.
//
// experiment-summary.json is the API's response for the fixture experiment of
// tests/report_fixture.py (pinned by tests/api/test_report_parity.py), and report.md is
// render_report's output for the same experiment (pinned by tests/test_report_golden.py).
// Rendering the page from one and reading the other closes the loop from storage to screen.
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { describe, expect, it } from 'vitest'
import golden from '../../../tests/golden/report.md?raw'
import type { ExperimentSummary } from '../api/types'
import summaryJson from '../test/experiment-summary.json?raw'
import { ExperimentView } from './ExperimentPage'

const summary = JSON.parse(summaryJson) as ExperimentSummary

/** Rows of the first Markdown table under `## heading`, header row included. */
function reportTable(heading: string): string[][] {
  const section = golden.split(`## ${heading}\n`)[1].split('\n## ')[0]
  return section
    .split('\n')
    .filter((line) => line.startsWith('|') && !line.includes('---|'))
    .map((line) =>
      line
        .slice(1, -1)
        .split(' | ')
        .map((c) => c.trim().replace(/\\\|/g, '|')),
    )
}

function pageTable(name: string): string[][] {
  const table = screen.getByRole('table', { name })
  return within(table)
    .getAllByRole('row')
    .map((row) => Array.from(row.querySelectorAll('th, td')).map((c) => c.textContent ?? ''))
}

function show(s: ExperimentSummary = summary) {
  render(
    <MemoryRouter>
      <ExperimentView
        summary={s}
        scenarios={[
          {
            id: 'must-escalate',
            title: 'Must escalate',
            difficulty: 'easy',
            failure_mode: 'A case that must be escalated rather than resolved',
            escalation_required: true,
            versions: 1,
          },
        ]}
      />
    </MemoryRouter>,
  )
}

describe('experiment page matches the report', () => {
  it.each([
    ['Results', 'Results'],
    ['Failed checks by agent', 'Failed checks by agent'],
    ['How runs ended', 'How runs ended'],
    ['Spend', 'Spend'],
    ['Handoffs', 'Handoffs'],
    ['By fault type', 'By fault type'],
    ['Clean vs perturbed', 'Clean vs perturbed'],
  ])('%s table', (pageName, reportHeading) => {
    show()
    expect(pageTable(pageName)).toEqual(reportTable(reportHeading))
  })

  it('by-scenario table has the report\'s "Successes per scenario" cells', () => {
    show()
    const rows = pageTable('Results by scenario').map((row, i) =>
      // The page adds each scenario's failure mode under its id.
      i === 0 ? row : [row[0].replace('A case that must be escalated rather than resolved', ''), ...row.slice(1)],
    )
    expect(rows).toEqual(reportTable('Successes per scenario'))
  })

  it('links counts to the failure explorer', () => {
    show()
    const link = screen.getAllByRole('link', { name: '0/2' })[0]
    expect(link).toHaveAttribute(
      'href',
      '/failures?experiment_id=1&agent=tool_using%3Agemini-3.8-flash&scenario=allergy-in-notes',
    )
    expect(screen.getByText(/tool_using:mystery-1 on must-escalate: 1\/2 runs evaluated/)).toBeInTheDocument()
  })

  it('links a perturbed count with failures to the failure explorer', () => {
    show()
    const table = screen.getByRole('table', { name: 'Clean vs perturbed' })
    const link = within(table).getByRole('link', { name: '0/2 (0%)' })
    expect(link).toHaveAttribute(
      'href',
      '/failures?experiment_id=1&agent=tool_using%3Agemini-3.8-flash&scenario=drug-interaction__remove_allergy',
    )
  })

  it('leaves out handoff and variant sections for old experiments', () => {
    show({
      ...summary,
      agents_summary: summary.agents_summary.map((a) => ({ ...a, handoff: null })),
      by_fault_type: [],
      pairs: [],
    })
    for (const name of ['Handoffs', 'By fault type', 'Clean vs perturbed'])
      expect(screen.queryByRole('table', { name })).not.toBeInTheDocument()
  })

  it('says so when no group is complete', () => {
    show({ ...summary, agents_summary: [] })
    expect(screen.getByText('No complete (agent, scenario) groups to summarise.')).toBeInTheDocument()
  })
})
