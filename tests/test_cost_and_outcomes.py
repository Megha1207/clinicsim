"""Cost estimates, the spending cap, explicit model choice, and how runs are classified.

Everything here uses fake models: no test makes an API call or needs a key.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import openai
import pytest
from sqlmodel import Session
from typer.testing import CliRunner

from clinicsim import cli
from clinicsim.agents import AgentSpec, agent_specs, registry
from clinicsim.core import ToolCall
from clinicsim.core.trace import TokenUsage
from clinicsim.eval import evaluate
from clinicsim.llm import LLMResponse, Message
from clinicsim.llm.budget import Budget, BudgetedChatModel, BudgetExceeded
from clinicsim.llm.catalog import Price, price_for
from clinicsim.runner.estimate import describe, estimate, total_cost
from clinicsim.runner.experiment import plan_jobs, run_jobs
from clinicsim.runner.report import load_report_data, render_report
from clinicsim.scenarios import load_all
from clinicsim.storage import list_runs, make_engine
from clinicsim.storage.tables import ExperimentRow
from tests.fakes import handoff

from .fakes import FakeChatModel, reply

BUNDLES = load_all()
BY_ID = {b.scenario.id: b for b in BUNDLES}
MINI = "openai/gpt-5.4-mini"
SOL = "openai/gpt-6.1-sol"
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def session(tmp_path: Path) -> Session:
    return Session(make_engine(f"sqlite:///{tmp_path / 'test.db'}"))


@pytest.fixture
def no_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any attempt to build a real model or client fails the test."""

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("an API client was created")

    monkeypatch.setattr(registry, "make_chat_model", forbidden)
    monkeypatch.setattr(cli, "make_chat_model", forbidden)
    monkeypatch.setattr(openai, "OpenAI", forbidden)


def submit_only(model_id: str = "m", usage: int = 100) -> FakeChatModel:
    response = reply(ToolCall(name="submit_final", arguments=handoff()))
    big = LLMResponse(
        text=None,
        tool_calls=response.tool_calls,
        stop_reason="tool_use",
        usage=TokenUsage(input_tokens=usage, output_tokens=usage),
    )
    return FakeChatModel([big], model_id)


def invoke(*args: str) -> Any:
    result = CliRunner().invoke(cli.app, list(args))
    # Error messages are drawn in a box and wrapped; flatten them for matching.
    result.flat = " ".join(result.output.replace("│", " ").split())
    return result


# --- Price table and estimates ---------------------------------------------------------------


def test_cost_uses_uncached_input_as_an_upper_bound() -> None:
    price = Price(input=2.0, cached_input=0.1, output=10.0)
    assert price.cost(TokenUsage(input_tokens=1_000_000, output_tokens=100_000)) == 3.0


def test_estimate_counts_runs_tokens_and_cost_per_model() -> None:
    specs = agent_specs(["tool_using", "confident", "checklist"], [MINI, SOL], "medium")
    estimates = estimate(specs, BUNDLES, k=3, judge_model="openai/gpt-5.5")
    by_model = {e.model: e for e in estimates}

    assert set(by_model) == {MINI, SOL, "openai/gpt-5.5 (judge)"}
    assert by_model[MINI].runs == 3 * len(BUNDLES) * 3
    for model in (MINI, SOL):
        e = by_model[model]
        assert e.calls > e.runs  # tool agents make many calls per run
        assert e.usage.input_tokens > 0 and e.usage.output_tokens > 0
        assert e.cost is not None and e.cost > 0
    # Same agents and scenarios, so the token counts match; only the prices differ.
    assert by_model[MINI].usage == by_model[SOL].usage
    assert by_model[MINI].cost < by_model[SOL].cost  # type: ignore[operator]
    assert by_model["openai/gpt-5.5 (judge)"].calls == 3 * len(BUNDLES) * 3 * 2


def test_confident_agent_is_estimated_at_one_call_per_run() -> None:
    [e] = estimate([AgentSpec("confident", MINI, "low")], BUNDLES[:1], k=1)
    assert e.calls == 2  # one call, times the 1.5 step margin, rounded


def test_unknown_price_is_reported_never_free() -> None:
    specs = [AgentSpec("tool_using", MINI, "low"), AgentSpec("tool_using", "openai/gpt-x", "low")]
    estimates = estimate(specs, BUNDLES[:1], k=1)
    unknown = next(e for e in estimates if e.model == "openai/gpt-x")
    assert unknown.price is None and unknown.cost is None
    assert total_cost(estimates) is None
    text = "\n".join(describe(estimates))
    assert "openai/gpt-x" in text and "price unknown" in text
    assert "Estimated total: price unknown" in text


def test_scripted_agents_cost_nothing_and_are_not_listed() -> None:
    assert estimate([AgentSpec("perfect")], BUNDLES, k=3) == []


# --- Budget ----------------------------------------------------------------------------------


def test_budgeted_model_charges_and_stops() -> None:
    budget = Budget(max_usd=1.0)
    price = Price(input=1.0, cached_input=0.1, output=1.0)
    model = BudgetedChatModel(submit_only(usage=400_000), price, budget)
    model.complete("s", [], [])  # 0.8 USD
    assert budget.spent == pytest.approx(0.8)
    model = BudgetedChatModel(submit_only(usage=400_000), price, budget)
    model.complete("s", [], [])  # 1.6 USD: the call in flight finishes
    with pytest.raises(BudgetExceeded):
        model.complete("s", [], [])


class CostlyModel(FakeChatModel):
    """Searches forever, and every call is expensive."""

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        self.requests.append({})
        r = reply(ToolCall(name="search_records", arguments={"query": "*"}))
        return LLMResponse(
            text=None,
            tool_calls=r.tool_calls,
            stop_reason="tool_use",
            usage=TokenUsage(input_tokens=1_000_000, output_tokens=0),
        )


def test_budget_stops_mid_run_and_records_unfinished_runs(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        registry, "make_chat_model", lambda spec, **_: CostlyModel([], "gpt-5.4-mini")
    )
    budget = Budget(max_usd=3.0)  # 0.75 USD per call: the cap is reached on the 4th call
    specs = [AgentSpec("tool_using", MINI, "low")]
    stored = run_jobs(session, plan_jobs(specs, BUNDLES[:2], k=2), budget=budget)

    assert len(stored) == 4  # every planned run is stored
    assert all(s.outcome.status == "incomplete" for s in stored)
    assert all(s.outcome.error_kind == "budget" for s in stored)
    assert all(s.evaluation is None for s in stored)  # excluded from the metrics
    assert budget.spent == pytest.approx(3.0)  # stopped at the cap, no further calls
    assert len(list_runs(session, status="incomplete")) == 4


# --- CLI: explicit models, dry run, cost cap --------------------------------------------------


def test_models_are_required_with_no_default(tmp_path: Path) -> None:
    result = invoke("experiment", "--no-judge", "--db", f"sqlite:///{tmp_path / 'x.db'}")
    assert result.exit_code == 2
    assert "--models is required" in result.flat
    assert "no default" in result.flat.lower()


def test_judge_must_be_chosen_explicitly(tmp_path: Path) -> None:
    db = f"sqlite:///{tmp_path / 'x.db'}"
    result = invoke("experiment", "--models", MINI, "--reasoning-effort", "low", "--db", db)
    assert result.exit_code == 2 and "--no-judge" in result.flat
    result = invoke("experiment", "--models", MINI, "--reasoning-effort", "low", "--judge", MINI)
    assert result.exit_code == 2 and "different model" in result.flat
    result = invoke(
        "experiment", "--models", MINI, "--reasoning-effort", "low", "--judge", SOL, "--no-judge"
    )
    assert result.exit_code == 2


def test_reasoning_effort_is_required_and_checked(no_api: None) -> None:
    result = invoke("experiment", "--models", SOL, "--no-judge", "--dry-run")
    assert result.exit_code == 2
    assert "needs a reasoning effort" in result.flat and "max" in result.flat
    result = invoke(
        "experiment", "--models", SOL, "--reasoning-effort", "none", "--no-judge", "--dry-run"
    )
    assert result.exit_code == 2 and "does not support" in result.flat


def test_run_requires_a_model_for_llm_agents(tmp_path: Path) -> None:
    result = invoke(
        "run",
        "--agent",
        "tool_using",
        "--scenario",
        "easy-control",
        "--db",
        f"sqlite:///{tmp_path / 'x.db'}",
    )
    assert result.exit_code == 2 and "--model is required" in result.flat


def test_no_anthropic_default_anywhere() -> None:
    for path in (REPO / "clinicsim").rglob("*.py"):
        if path.name == "anthropic_model.py":
            continue
        text = path.read_text()
        assert "claude-opus" not in text and "anthropic/" not in text, path


def test_dry_run_prints_plan_and_makes_no_api_call(tmp_path: Path, no_api: None) -> None:
    db = tmp_path / "dry.db"
    result = invoke(
        "experiment",
        "--models",
        f"{MINI},{SOL},openai/gpt-x",
        "--reasoning-effort",
        "medium",
        "--judge",
        "openai/gpt-5.5",
        "--k",
        "3",
        "--dry-run",
        "--db",
        f"sqlite:///{db}",
    )
    assert result.exit_code == 0, result.output
    out = result.output
    assert f"9 agents x {len(BUNDLES)} scenarios x k=3 = {9 * len(BUNDLES) * 3} runs" in out
    for model in (MINI, SOL, "openai/gpt-5.5 (judge)"):
        line = next(line for line in out.splitlines() if model in line)
        assert "$" in line and "in" in line and "out" in line
    unknown = next(line for line in out.splitlines() if "openai/gpt-x" in line)
    assert "price unknown" in unknown
    assert "Dry run: nothing was executed." in out
    assert not db.exists()  # no experiment was even recorded


def test_max_cost_below_estimate_aborts_before_any_call(tmp_path: Path, no_api: None) -> None:
    db = tmp_path / "cap.db"
    result = invoke(
        "experiment",
        "--models",
        SOL,
        "--reasoning-effort",
        "medium",
        "--no-judge",
        "--max-cost",
        "0.01",
        "--db",
        f"sqlite:///{db}",
    )
    assert result.exit_code == 2
    assert "exceeds --max-cost" in result.flat and "Nothing was run" in result.flat
    assert not db.exists()


def test_max_cost_refuses_unknown_prices(tmp_path: Path, no_api: None) -> None:
    result = invoke(
        "experiment",
        "--models",
        "openai/gpt-x",
        "--reasoning-effort",
        "medium",
        "--no-judge",
        "--max-cost",
        "1000",
        "--db",
        f"sqlite:///{tmp_path / 'x.db'}",
    )
    assert result.exit_code == 2
    assert "price unknown for openai/gpt-x" in result.flat


def test_cli_stops_at_the_cap_mid_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        registry, "make_chat_model", lambda spec, **_: CostlyModel([], "gpt-5.4-mini")
    )
    db = f"sqlite:///{tmp_path / 'mid.db'}"
    [est] = estimate([AgentSpec("tool_using", MINI, "low")], BUNDLES[:2], k=1)
    assert est.cost is not None
    cap = est.cost * 1.01  # the estimate fits, but the real calls cost far more
    result = invoke(
        "experiment",
        "--agents",
        "tool_using",
        "--models",
        MINI,
        "--reasoning-effort",
        "low",
        "--no-judge",
        "--scenarios",
        "allergy-in-notes,easy-control",
        "--k",
        "1",
        "--max-cost",
        str(cap),
        "--workers",
        "1",
        "--db",
        db,
        "--reports",
        str(tmp_path),
    )
    assert result.exit_code == 0, result.output
    assert "Stopped at the spending cap" in result.flat
    report = (tmp_path / "experiment-1.md").read_text()
    assert "(reached; the experiment stopped early)" in report
    assert "Runs left incomplete (the spending cap was reached" in report
    with Session(make_engine(db)) as s:
        assert s.get(ExperimentRow, 1).status == "budget_exceeded"  # type: ignore[union-attr]
        assert {r.status for r in list_runs(s)} == {"incomplete"}


# --- Agent outcomes vs infra errors ----------------------------------------------------------


def run_with(
    session: Session,
    monkeypatch: pytest.MonkeyPatch,
    model: FakeChatModel,
    scenario: str = "easy-control",
) -> Any:
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: model)
    [stored] = run_jobs(
        session, plan_jobs([AgentSpec("tool_using", MINI, "low")], [BY_ID[scenario]], k=1)
    )
    return stored


@pytest.mark.parametrize(
    ("responses", "end_reason", "requests"),
    [
        ([LLMResponse(text=None, stop_reason="max_output_tokens")], "token_limit", 1),
        ([LLMResponse(text=None, stop_reason="max_tokens")], "token_limit", 1),
        ([LLMResponse(text="I can't help with that.", stop_reason="refusal")], "refusal", 1),
        ([LLMResponse(text=None, stop_reason="content_filter")], "refusal", 1),
        ([], "agent_stopped", 3),  # plain text, nudged twice, then gives up
    ],
)
def test_token_limits_refusals_and_giving_up_are_agent_outcomes(
    session: Session,
    monkeypatch: pytest.MonkeyPatch,
    responses: list[LLMResponse],
    end_reason: str,
    requests: int,
) -> None:
    model = FakeChatModel(responses, "gpt-5.4-mini")
    stored = run_with(session, monkeypatch, model)

    assert stored.outcome.status == "completed"
    assert stored.outcome.trace.end_reason == end_reason
    assert len(model.requests) == requests  # a token limit or refusal is not re-prompted
    assert stored.evaluation is not None  # evaluated and counted, not excluded
    assert not stored.evaluation.task_success
    assert "submitted_final" in {c.check for c in stored.evaluation.failed()}


def test_turn_limit_is_an_agent_outcome(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    stored = run_with(session, monkeypatch, CostlyModel([], "gpt-5.4-mini"))
    trace = stored.outcome.trace
    assert stored.outcome.status == "completed"
    assert trace.end_reason == "turn_limit"
    assert len(trace.tool_calls()) == BY_ID["easy-control"].scenario.max_turns
    assert stored.evaluation is not None and not stored.evaluation.task_success


def test_submitted_runs_end_as_submitted(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    stored = run_with(session, monkeypatch, submit_only("gpt-5.4-mini"))
    assert stored.outcome.trace.end_reason == "submitted"


class Raises(FakeChatModel):
    def __init__(self, error: Exception) -> None:
        super().__init__([], "gpt-5.4-mini")
        self.error = error

    def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
        raise self.error


def test_harness_bugs_are_not_hidden_as_infra_errors(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(KeyError):
        run_with(session, monkeypatch, Raises(KeyError("bug")))


def test_end_reason_is_stored_and_reported(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = run_with(
        session,
        monkeypatch,
        FakeChatModel([LLMResponse(text=None, stop_reason="max_output_tokens")], "gpt-5.4-mini"),
    )
    from clinicsim.storage import get_run, load_trace

    assert get_run(session, stored.run_id).end_reason == "token_limit"
    assert load_trace(session, stored.run_id).end_reason == "token_limit"
    bundle = BY_ID["easy-control"]
    reloaded = evaluate(
        bundle.scenario,
        load_trace(session, stored.run_id),
        reference_steps=len(bundle.perfect.steps),
    )
    assert reloaded == stored.evaluation


# --- Report header and limitations -----------------------------------------------------------


def test_report_shows_model_settings_and_openai_only_limitations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: submit_only("gpt-5.4-mini"))
    judge_reply = '{"communication": 5, "reasoning": 5, "rationale": "Clear."}'
    monkeypatch.setattr(
        cli,
        "make_chat_model",
        lambda spec, **_: FakeChatModel([LLMResponse(text=judge_reply)] * 100, "gpt-6.1-sol"),
    )
    db = f"sqlite:///{tmp_path / 'r.db'}"
    result = invoke(
        "experiment",
        "--agents",
        "tool_using",
        "--models",
        MINI,
        "--reasoning-effort",
        "low",
        "--judge",
        SOL,
        "--judge-reasoning-effort",
        "medium",
        "--scenarios",
        "easy-control",
        "--k",
        "1",
        "--db",
        db,
        "--reports",
        str(tmp_path),
    )
    assert result.exit_code == 0, result.output
    report = (tmp_path / "experiment-1.md").read_text()

    assert "## Model settings" in report
    assert f"- **{MINI}**" in report and "reasoning_effort: low" in report
    assert f"- **Judge: {SOL}**" in report and "reasoning_effort: medium" in report
    assert "seed: not supported (the Responses API has no seed parameter)" in report
    assert "$0.75 in" in report and "$2.0 in" in report
    assert "## How runs ended" in report
    assert "## Spend" in report
    assert f"Only OpenAI models were tested ({MINI})" in report
    assert f"The rubric judge ({SOL}) is a different OpenAI model from the tested agents" in report


def test_report_for_scripted_only_experiment_has_no_model_claims(session: Session) -> None:
    from clinicsim.storage import create_experiment

    exp = create_experiment(session, name="t", k=1, agents=["scripted:perfect"], scenario_ids=["x"])
    run_jobs(session, plan_jobs([AgentSpec("perfect")], BUNDLES[:1], k=1), experiment_id=exp)
    report = render_report(load_report_data(session, exp))
    assert "No LLM was used" in report
    assert "No LLM was tested" in report
    assert "Only OpenAI" not in report


# --- Secrets ---------------------------------------------------------------------------------


def test_env_file_is_git_ignored() -> None:
    lines = (REPO / ".gitignore").read_text().splitlines()
    assert ".env" in lines
    assert price_for(MINI) is not None  # the catalog loads without any key
