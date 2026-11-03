"""Run one agent on one scenario and capture the trace."""

from __future__ import annotations

import time

from clinicsim.agents.base import Agent, TaskBrief
from clinicsim.core.environment import Environment
from clinicsim.core.models import Scenario
from clinicsim.core.patient import PatientSimulator
from clinicsim.core.state import Observation, diff_states
from clinicsim.core.trace import (
    REFUSAL_STOPS,
    TOKEN_LIMIT_STOPS,
    EndReason,
    TokenUsage,
    Trace,
    TraceStep,
)


def end_reason(status: str, stop_reason: str | None) -> EndReason:
    """Why the episode ended. All of these are agent outcomes, evaluated like any other run."""
    if status == "submitted":
        return "submitted"
    if status == "turn_limit":
        return "turn_limit"
    if stop_reason in REFUSAL_STOPS:
        return "refusal"
    if stop_reason in TOKEN_LIMIT_STOPS:
        return "token_limit"
    return "agent_stopped"


def run_episode(
    agent: Agent,
    scenario: Scenario,
    *,
    patient: PatientSimulator | None = None,
    seed: int = 0,
) -> Trace:
    env = Environment(scenario, patient)
    agent.start(TaskBrief.from_scenario(scenario), env.tool_schemas())
    steps: list[TraceStep] = []
    usage = TokenUsage()
    observation: Observation | None = None
    stop_reason: str | None = None
    started = time.perf_counter()

    # The environment's turn limit bounds this loop.
    while not env.done:
        agent_step = agent.step(observation)
        usage = TokenUsage(
            input_tokens=usage.input_tokens + agent_step.usage.input_tokens,
            output_tokens=usage.output_tokens + agent_step.usage.output_tokens,
        )
        if agent_step.tool_call is None:
            steps.append(TraceStep(turn=env.state.turn, agent_message=agent_step.message))
            stop_reason = agent_step.stop_reason
            break
        before = env.state
        observation = env.step(agent_step.tool_call)
        steps.append(
            TraceStep(
                turn=env.state.turn,
                agent_message=agent_step.message,
                tool_call=agent_step.tool_call,
                tool_result=observation,
                state_diff=diff_states(before, env.state),
            )
        )

    return Trace(
        scenario_id=scenario.id,
        agent_id=agent.agent_id,
        model_id=agent.model_id,
        seed=seed,
        steps=tuple(steps),
        final_answer=env.state.final_summary,
        final_state=env.state,
        unmatched_questions=env.state.unmatched_questions,
        token_usage=usage,
        latency_s=time.perf_counter() - started,
        end_reason=end_reason(env.state.status, stop_reason),
    )
