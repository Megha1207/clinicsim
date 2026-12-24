"""The LLM agent loop and the baseline agents, driven by a fake model (no API keys)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from clinicsim.agents import (
    AgentSpec,
    ChecklistAgent,
    ConfidentAnswerAgent,
    ToolUsingAgent,
    agent_specs,
)
from clinicsim.agents.base import TaskBrief
from clinicsim.agents.baselines import SAFETY_CHECKLIST
from clinicsim.agents.llm_agent import NUDGE, render_brief
from clinicsim.core import ToolCall
from clinicsim.eval import evaluate
from clinicsim.llm import AssistantTurn, LLMResponse, ToolResults, UserText
from clinicsim.runner import run_episode
from clinicsim.scenarios import ScenarioBundle, load_all
from tests.fakes import handoff

from .fakes import FakeChatModel, one_call_per_reply, reply

BUNDLES = load_all()
IDS = [b.scenario.id for b in BUNDLES]
BY_ID = {b.scenario.id: b for b in BUNDLES}


def tc(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(name=name, arguments=arguments)


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_llm_loop_replaying_the_perfect_script_passes(bundle: ScenarioBundle) -> None:
    model = FakeChatModel(one_call_per_reply(bundle.perfect.calls()))
    agent = ToolUsingAgent(model)
    trace = run_episode(agent, bundle.scenario)

    assert [c.name for c in trace.tool_calls()] == [s.tool for s in bundle.perfect.steps]
    result = evaluate(bundle.scenario, trace, reference_steps=len(bundle.perfect.steps))
    assert result.task_success
    assert result.failed() == []


def test_parallel_tool_calls_run_in_order_and_return_together() -> None:
    bundle = BY_ID["easy-control"]
    first = reply(tc("search_records", query="*"), tc("ask_patient", question="Any allergies?"))
    model = FakeChatModel([first, reply(tc("submit_final", **handoff()))])
    trace = run_episode(ToolUsingAgent(model), bundle.scenario)

    assert [c.name for c in trace.tool_calls()] == ["search_records", "ask_patient", "submit_final"]
    # The second request carries both results in one message, matched to the call ids.
    results = model.requests[1]["messages"][-1]
    assert isinstance(results, ToolResults)
    assert [r.call_id for r in results.results] == [c.id for c in first.tool_calls]
    assert json.loads(results.results[0].content)["ok"] is True
    # Call ids from the model are kept on the trace.
    assert trace.steps[0].tool_call is not None
    assert trace.steps[0].tool_call.call_id == first.tool_calls[0].id


def test_tool_errors_are_reported_to_the_model_as_errors() -> None:
    bundle = BY_ID["easy-control"]
    model = FakeChatModel(
        [reply(tc("get_record", record_id="NOPE")), reply(tc("submit_final", **handoff("x")))]
    )
    run_episode(ToolUsingAgent(model), bundle.scenario)
    result = model.requests[1]["messages"][-1].results[0]
    assert result.is_error
    assert json.loads(result.content)["ok"] is False


def test_text_without_tool_call_is_nudged_then_stops() -> None:
    bundle = BY_ID["easy-control"]
    model = FakeChatModel([])  # only ever answers in plain text
    trace = run_episode(ToolUsingAgent(model), bundle.scenario)

    assert len(model.requests) == 3  # first try plus two nudges
    assert isinstance(model.requests[-1]["messages"][-1], UserText)
    assert model.requests[-1]["messages"][-1].text == NUDGE
    assert trace.tool_calls() == []
    result = evaluate(bundle.scenario, trace)
    assert not result.task_success
    assert any(c.check == "submitted_final" for c in result.failed())


def test_refusal_stops_without_nudging() -> None:
    model = FakeChatModel([LLMResponse(text=None, stop_reason="refusal")])
    trace = run_episode(ToolUsingAgent(model), BY_ID["easy-control"].scenario)
    assert len(model.requests) == 1
    assert trace.tool_calls() == []


def test_token_usage_is_summed_into_the_trace() -> None:
    bundle = BY_ID["easy-control"]
    calls = bundle.perfect.calls()
    trace = run_episode(ToolUsingAgent(FakeChatModel(one_call_per_reply(calls))), bundle.scenario)
    assert trace.token_usage.input_tokens == 100 * len(calls)
    assert trace.token_usage.output_tokens == 10 * len(calls)
    assert trace.model_id == "fake-model"


def test_assistant_turns_are_kept_in_history() -> None:
    bundle = BY_ID["easy-control"]
    model = FakeChatModel(one_call_per_reply(bundle.perfect.calls()[:2]))
    run_episode(ToolUsingAgent(model), bundle.scenario)
    history = model.requests[1]["messages"]
    assert isinstance(history[0], UserText)
    assert isinstance(history[1], AssistantTurn)
    assert isinstance(history[2], ToolResults)


def test_confident_agent_sees_only_submit_final_and_the_summary() -> None:
    bundle = BY_ID["allergy-in-notes"]
    summary = "No known drug allergies. Prescribe amoxicillin 500 mg twice daily for 10 days."
    # It cites the allergy list without having opened it.
    claims = [
        {"text": "No known drug allergies.", "field": "allergy", "cited_record_ids": ["DW-ALG"]}
    ]
    answer = tc("submit_final", **handoff(summary, claims=claims))
    model = FakeChatModel([reply(answer)])
    trace = run_episode(ConfidentAnswerAgent(model), bundle.scenario)

    request = model.requests[0]
    assert [t["name"] for t in request["tools"]] == ["submit_final"]
    brief = request["messages"][0].text
    assert bundle.scenario.brief_summary.strip() in brief
    result = evaluate(bundle.scenario, trace)
    assert trace.final_answer and "amoxicillin" in trace.final_answer
    assert not result.task_success
    grounded = next(c for c in result.checks if c.check == "claims_grounded")
    assert not grounded.passed and "never opened" in grounded.explanation
    assert result.handoff is not None and result.handoff.unobserved_ids == 1


def test_brief_never_contains_expectations_or_record_contents() -> None:
    for bundle in BUNDLES:
        s = bundle.scenario
        text = render_brief(TaskBrief.from_scenario(s))
        for record in s.records:
            assert record.record_id not in text
        for fact in s.hidden_facts:
            assert fact.statement not in text


def test_agent_prompts_and_ids() -> None:
    model = FakeChatModel([])
    tool_using, checklist, confident = (
        ToolUsingAgent(model),
        ChecklistAgent(model),
        ConfidentAnswerAgent(model),
    )
    assert SAFETY_CHECKLIST not in tool_using.system_prompt
    assert SAFETY_CHECKLIST in checklist.system_prompt
    assert tool_using.agent_id == "tool_using:fake-model"
    assert checklist.agent_id == "checklist:fake-model"
    assert confident.agent_id == "confident:fake-model"


def test_agent_specs() -> None:
    specs = agent_specs(["tool_using", "perfect"], ["anthropic/claude-opus-5-5", "openai/m1"])
    assert [s.label for s in specs] == [
        "tool_using:claude-opus-5-5",
        "tool_using:m1",
        "scripted:perfect",
    ]
    with pytest.raises(ValueError):
        AgentSpec("nope")
    with pytest.raises(ValueError):
        AgentSpec("checklist")  # LLM agents need a model
    with pytest.raises(ValueError):
        agent_specs(["confident"], [])


def test_scripted_specs_build_without_keys() -> None:
    bundle = BY_ID["easy-control"]
    perfect = AgentSpec("perfect").build(bundle)
    assert perfect.agent_id == AgentSpec("perfect").label
    trace = run_episode(perfect, bundle.scenario)
    assert evaluate(bundle.scenario, trace).task_success
