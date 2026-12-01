# Backlog

## Done in phase 4 (phases 1-4: core benchmark)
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

## Phase A (done 2026-12-02)
- Per-call telemetry (llm_calls), partial traces for failed runs, Alembic, stale-experiment
  cleanup, analytics shared by report and API, read-only API, seed data, React dashboard.

## Later (from phase A)
- Route-level code splitting in the dashboard (the main chunk is over 500 KB, mostly charts).
- Run a second free-tier model (gemini-3.8-flash or groq gpt-oss-120b) for a real
  comparison, if quota allows: always `--dry-run` and `--max-cost 0` first.
