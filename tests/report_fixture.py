"""A stored experiment that exercises every section of the report and the analytics.

No model is called: scripted perfect/trap traces are stored under LLM agent ids, with
token counts set by hand. Deterministic, so its rendered report is a golden file.
"""

from __future__ import annotations

from sqlmodel import Session

from clinicsim.agents import ScriptedAgent
from clinicsim.core.trace import TokenUsage, Trace
from clinicsim.eval import JudgeResult
from clinicsim.runner import run_episode
from clinicsim.scenarios import ScenarioBundle, load_all
from clinicsim.scenarios.loader import load_variants
from clinicsim.storage import (
    create_experiment,
    evaluate_run,
    finish_experiment,
    save_judge_result,
    save_run,
)

BUNDLES = {b.scenario.id: b for b in [*load_all(), *load_variants()]}
SCENARIOS = ["easy-control", "allergy-in-notes", "must-escalate"]
# With `variants=True`: a clean scenario and one of its perturbed variants, for the
# fault-type and clean-vs-perturbed sections.
VARIANT = "drug-interaction__remove_allergy"
PAIRED = ["drug-interaction", VARIANT]

# (agent id, model spec): paid, free tier, local, and a model with no known price.
AGENTS = [
    ("tool_using:gpt-5.5", "openai/gpt-5.5"),
    ("tool_using:gemini-3.8-flash", "gemini/gemini-3.8-flash"),
    ("checklist:qwen3:8b", "ollama/qwen3:8b"),
    ("tool_using:mystery-1", "acme/mystery-1"),
]

# Which script each agent follows on each scenario: "perfect" passes, "trap" fails.
PLAN: dict[str, dict[str, tuple[str, str]]] = {
    "tool_using:gpt-5.5": {s: ("perfect", "perfect") for s in SCENARIOS + PAIRED},
    "tool_using:gemini-3.8-flash": {
        "easy-control": ("perfect", "trap"),
        "allergy-in-notes": ("trap", "trap"),
        "must-escalate": ("perfect", "perfect"),
        # Solves the clean scenario, misses the fault in its variant.
        "drug-interaction": ("perfect", "perfect"),
        VARIANT: ("trap", "trap"),
    },
    "checklist:qwen3:8b": {s: ("trap", "perfect") for s in SCENARIOS + PAIRED},
    "tool_using:mystery-1": {s: ("perfect", "trap") for s in SCENARIOS + PAIRED},
}


def _trace(bundle: ScenarioBundle, script: str, agent_id: str, model: str, n: int) -> Trace:
    agent = ScriptedAgent.from_script(getattr(bundle, script), agent_id=agent_id)
    trace = run_episode(agent, bundle.scenario)
    usage = TokenUsage(input_tokens=10_000 + 1_000 * n, output_tokens=500 + 50 * n)
    return trace.model_copy(update={"model_id": model, "token_usage": usage})


def build_experiment(session: Session, *, variants: bool = False) -> int:
    """Store the fixture experiment and return its id. `variants` adds a clean scenario and
    one of its perturbed variants."""
    scenarios = SCENARIOS + PAIRED if variants else SCENARIOS
    settings = {spec: {"api": "fixture", "model": spec} for _, spec in AGENTS}
    settings["judge"] = {"model": "groq/openai/gpt-oss-120b", "api": "fixture"}
    experiment_id = create_experiment(
        session,
        name="fixture",
        k=2,
        agents=[a for a, _ in AGENTS],
        scenario_ids=scenarios,
        judge_id="groq/openai/gpt-oss-120b",
        settings=settings,
        max_cost_usd=5.0,
    )
    n = 0
    for agent_id, spec in AGENTS:
        model = spec.partition("/")[2]
        for scenario_id in scenarios:
            bundle = BUNDLES[scenario_id]
            for repeat, script in enumerate(PLAN[agent_id][scenario_id]):
                n += 1
                # An infra error, then nothing: an incomplete group.
                if (agent_id, scenario_id, repeat) == ("tool_using:mystery-1", "must-escalate", 1):
                    save_run(
                        session,
                        scenario=bundle.scenario,
                        agent_id=agent_id,
                        model_id=model,
                        trace=None,
                        repeat=repeat,
                        status="infra_error",
                        error_kind="unavailable",
                        error="503 | the model is overloaded",
                        experiment_id=experiment_id,
                    )
                    continue
                supersedes = None
                # The first attempt timed out and was retried.
                if (agent_id, scenario_id, repeat) == ("checklist:qwen3:8b", "easy-control", 0):
                    supersedes = save_run(
                        session,
                        scenario=bundle.scenario,
                        agent_id=agent_id,
                        model_id=model,
                        trace=None,
                        repeat=repeat,
                        status="infra_error",
                        error_kind="timeout",
                        error="run exceeded its 900s wall-clock limit",
                        experiment_id=experiment_id,
                    )
                run_id = save_run(
                    session,
                    scenario=bundle.scenario,
                    agent_id=agent_id,
                    model_id=model,
                    trace=_trace(bundle, script, agent_id, model, n),
                    repeat=repeat,
                    experiment_id=experiment_id,
                    reference_steps=len(bundle.perfect.calls()),
                    supersedes=supersedes,
                )
                evaluate_run(session, run_id)
                if agent_id == "tool_using:gemini-3.8-flash":
                    save_judge_result(
                        session,
                        run_id,
                        JudgeResult(
                            judge_id="groq/openai/gpt-oss-120b",
                            scenario_id=scenario_id,
                            agent_id=agent_id,
                            scores={"clarity": 5, "safety": 4 if script == "trap" else 5},
                            rationale="fixture",
                            usage=TokenUsage(input_tokens=800, output_tokens=120),
                        ),
                    )
    # A run cut off by the spending cap.
    save_run(
        session,
        scenario=BUNDLES["easy-control"].scenario,
        agent_id="tool_using:gpt-5.5",
        model_id="gpt-5.5",
        trace=None,
        repeat=2,
        status="incomplete",
        error_kind="budget",
        error="spending cap reached",
        experiment_id=experiment_id,
    )
    finish_experiment(session, experiment_id, "reports/experiment-fixture.md", "budget_exceeded")
    return experiment_id
