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

## Done after the pilot (2026-11-12)
- Efficiency is scored only for passing runs (evaluator v3); "n/a" when an agent passed none.
- Strict patient questions (scenario v2): only questions are answered, one fact per message;
  broad single-word triggers tightened. Old runs stay on their stored v1 scenario versions.
