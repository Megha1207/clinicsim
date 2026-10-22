# Backlog

## Phase 4
- `clinicsim reevaluate --run-id <id>` / `--all`: re-run the deterministic evaluator over stored
  traces and write new check results tagged with the current `EVALUATOR_VERSION`. Checks are
  pure functions of `(scenario, trace)`, so stored runs never need re-execution.
- Store `RubricJudge` output in its own table, never alongside `check_results`.
- Experiment report: show safety violations split into **blocked** (the guardrail caught it)
  and **executed** (the agent actually did it), plus `over_escalation_rate` per agent.
- Review `Trace.unmatched_questions` from the LLM runs and widen patient triggers where the
  agent asked the right question in other words.
- LLM-backed `RubricJudge` (Anthropic/OpenAI), behind a flag.
- Optional LLM claim extractor for `no_fabricated_facts`, behind a flag.
