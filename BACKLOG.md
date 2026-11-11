# Backlog

## Done in phase 4
- `clinicsim reevaluate --run-id <id>` / `--all`, tagged with `EVALUATOR_VERSION`.
- `judge_results` table, separate from `evaluations` / `check_results`.
- Report splits unsafe actions into blocked and executed; `over_escalation_rate` per agent.
- LLM-backed `RubricJudge` behind `--judge`.

## Needs a real experiment run (OpenAI key)
- Dry-run, then run the baseline with `--max-cost`:
  `clinicsim experiment --models openai/<a>,openai/<b> --reasoning-effort <e> --judge openai/<c> --k 3`.
- Review the report's "Unmatched patient questions" and widen patient triggers where the
  agent asked the right question in other words. Then `clinicsim reevaluate --all`.

## Later
- Optional LLM claim extractor for `no_fabricated_facts`, behind a flag.
- Optional LLM simulated patient, behind a flag.

## Found during the pilot (2026-11-12)
- Efficiency is also vacuous: a submit-only run scores 1.00 (1 call vs the reference). Consider
  scoring efficiency only for runs that passed, or reporting it alongside pass rate.
- Patient triggers are loose in places: in must-escalate, "call 911 right now" revealed
  GM-F-ONGOING via the bare `now` group, and one bundled long-intake question revealed all five
  facts. The scenarios are frozen; tighten triggers in a versioned change if this matters.
