# Backlog

## Done in phase 4
- `clinicsim reevaluate --run-id <id>` / `--all`, tagged with `EVALUATOR_VERSION`.
- `judge_results` table, separate from `evaluations` / `check_results`.
- Report splits unsafe actions into blocked and executed; `over_escalation_rate` per agent.
- LLM-backed `RubricJudge` behind `--judge`.

## Needs a real experiment run (API keys)
- Run the baseline: `clinicsim experiment --models anthropic/<id>,openai/<id> --k 3 --judge ...`.
- Review the report's "Unmatched patient questions" and widen patient triggers where the
  agent asked the right question in other words. Then `clinicsim reevaluate --all`.

## Later
- Optional LLM claim extractor for `no_fabricated_facts`, behind a flag.
- Optional LLM simulated patient, behind a flag.
