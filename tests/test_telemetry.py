"""Per-call telemetry: every model call is recorded with tokens, latency, cost and retries,
linked to the trace steps it produced, stored, and reloaded."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from sqlmodel import Session

from clinicsim.agents import registry
from clinicsim.agents.registry import AgentSpec
from clinicsim.eval import LLMRubricJudge
from clinicsim.llm import LLMResponse, Message, calls
from clinicsim.llm.calls import CallContext, ObservedChatModel, call_context
from clinicsim.runner.experiment import execute, plan_jobs, run_jobs
from clinicsim.scenarios import load_all
from clinicsim.storage import llm_calls, load_trace, make_engine
from tests.fakes import FakeChatModel, one_call_per_reply, reply

BY_ID = {b.scenario.id: b for b in load_all()}
EASY = BY_ID["easy-control"]
FLASH = "gemini/gemini-3.8-flash"  # free tier, with a paid price if billing were enabled


@pytest.fixture
def session(tmp_path: Path) -> Session:
    return Session(make_engine(f"sqlite:///{tmp_path / 't.db'}"))


def use_model(monkeypatch: pytest.MonkeyPatch, model: Any) -> None:
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: model)


def easy_job() -> Any:
    [job] = plan_jobs([AgentSpec("tool_using", FLASH, "low")], [EASY], k=1)
    return job


def test_every_call_is_recorded_and_linked_to_its_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    perfect = EASY.perfect.calls()
    # The first response asks for two tool calls at once; the rest one each.
    responses = [
        reply(perfect[0], perfect[1], text="Two lookups."),
        *one_call_per_reply(perfect[2:]),
    ]
    use_model(monkeypatch, FakeChatModel(responses, "gemini-3.8-flash"))
    trace = execute(easy_job()).trace
    assert trace is not None and trace.end_reason == "submitted"

    assert [c.index for c in trace.llm_calls] == list(range(1, len(perfect)))
    assert [s.llm_call for s in trace.steps[:3]] == [1, 1, 2]
    assert all(s.started_at is not None for s in trace.steps)
    assert {s.llm_call for s in trace.steps} <= {c.index for c in trace.llm_calls}
    first = trace.llm_calls[0]
    assert first.model == FLASH and first.role == "agent"
    assert [t["name"] for t in first.tool_calls] == [perfect[0].name, perfect[1].name]
    assert first.text == "Two lookups."
    # Token totals of the run equal the sum over its calls.
    assert sum(c.input_tokens for c in trace.llm_calls) == trace.token_usage.input_tokens
    assert sum(c.output_tokens for c in trace.llm_calls) == trace.token_usage.output_tokens


def test_calls_carry_their_cost_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    use_model(monkeypatch, FakeChatModel(one_call_per_reply(EASY.perfect.calls())))
    trace = execute(easy_job()).trace
    assert trace is not None
    for c in trace.llm_calls:
        assert c.cost_basis == "free_tier" and c.cost_usd == 0.0
        assert c.if_billed_usd is not None and c.if_billed_usd > 0


def test_unpriced_models_have_unknown_cost() -> None:
    context = CallContext(run="t")
    with call_context(context):
        ObservedChatModel(FakeChatModel([reply()]), "acme/mystery").complete("s", [], [])
    [call] = context.recorded()
    assert (call.cost_basis, call.cost_usd) == ("unknown", None)


class RetryingModel:
    """Fails twice inside one call (as an adapter's retry loop would), then answers."""

    provider = "fake"
    model_id = "m"

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        calls.before_retry(0.0, "503 overloaded")
        calls.before_retry(0.0, "503 overloaded")
        return reply()


def test_retries_within_a_call_are_counted() -> None:
    context = CallContext(run="t")
    model = ObservedChatModel(RetryingModel(), "ollama/m")
    with call_context(context):
        model.complete("s", [], [])
        model.complete("s", [], [])
    assert [c.retries for c in context.recorded()] == [2, 2]
    assert [c.cost_basis for c in context.recorded()] == ["local", "local"]


class BrokenModel:
    provider = "fake"
    model_id = "m"

    def complete(self, *_: Any) -> LLMResponse:
        raise RuntimeError("connection reset")


def test_failed_calls_are_recorded_with_their_error() -> None:
    context = CallContext(run="t")
    with call_context(context), pytest.raises(RuntimeError):
        ObservedChatModel(BrokenModel(), FLASH).complete("s", [], [])
    [call] = context.recorded()
    assert call.error and "connection reset" in call.error
    assert (call.input_tokens, call.output_tokens, call.cost_usd) == (0, 0, 0.0)


def test_calls_are_stored_and_reloaded_with_the_trace(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_model(monkeypatch, FakeChatModel(one_call_per_reply(EASY.perfect.calls())))
    [stored] = run_jobs(session, [easy_job()])
    original = stored.outcome.trace
    assert original is not None
    reloaded = load_trace(session, stored.run_id)
    assert reloaded.llm_calls == original.llm_calls
    assert reloaded.steps == original.steps  # llm_call links and start times included
    assert len(reloaded.llm_calls) == len(EASY.perfect.calls())


def test_judge_calls_are_stored_apart_from_the_agents(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_model(monkeypatch, FakeChatModel(one_call_per_reply(EASY.perfect.calls())))
    judge_model = FakeChatModel(
        [LLMResponse(text='{"communication": 5, "reasoning": 4, "rationale": "ok"}')], "j"
    )
    judge = LLMRubricJudge(ObservedChatModel(judge_model, "groq/openai/gpt-oss-120b"))
    [stored] = run_jobs(session, [easy_job()], judge=judge)
    every = llm_calls(session, stored.run_id)
    judged = [c for c in every if c.role == "judge"]
    assert len(judged) == 1 and judged[0].model == "groq/openai/gpt-oss-120b"
    assert judged[0].cost_basis == "free_tier"
    # The agent's trace holds only the agent's calls.
    assert all(c.role == "agent" for c in load_trace(session, stored.run_id).llm_calls)


def test_scripted_agents_make_no_calls(session: Session) -> None:
    [job] = plan_jobs([AgentSpec("perfect")], [EASY], k=1)
    trace = execute(job).trace
    assert trace is not None
    assert trace.llm_calls == () and all(s.llm_call is None for s in trace.steps)
