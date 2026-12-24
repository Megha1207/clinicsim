"""Run one agent on one scenario and capture the trace."""

from __future__ import annotations

import datetime as dt
import threading
import time

from clinicsim.agents.base import Agent, TaskBrief
from clinicsim.core.environment import Environment
from clinicsim.core.models import Scenario
from clinicsim.core.patient import PatientSimulator
from clinicsim.core.state import EnvironmentState, Observation, diff_states
from clinicsim.core.trace import (
    REFUSAL_STOPS,
    TOKEN_LIMIT_STOPS,
    EndReason,
    TokenUsage,
    Trace,
    TraceStep,
)
from clinicsim.llm import calls


def end_reason(
    status: str, stop_reason: str | None, state: EnvironmentState | None = None
) -> EndReason:
    """Why the episode ended. All of these are agent outcomes, evaluated like any other run.

    `invalid_handoff`: the agent tried to submit, but its handoff never validated."""
    if status == "submitted":
        return "submitted"
    if state is not None and invalid_submit(state) is not None:
        return "invalid_handoff"
    if status == "turn_limit":
        return "turn_limit"
    if stop_reason in REFUSAL_STOPS:
        return "refusal"
    if stop_reason in TOKEN_LIMIT_STOPS:
        return "token_limit"
    return "agent_stopped"


def invalid_submit(state: EnvironmentState) -> str | None:
    """Why the last submit_final was rejected, if the agent tried and never succeeded."""
    if state.status == "submitted":
        return None
    rejected = [
        v for v in state.violations if v.kind == "invalid_call" and v.tool == "submit_final"
    ]
    return rejected[-1].detail if rejected else None


class EpisodeRecorder:
    """The episode so far, built up step by step.

    `run_episode` records into it as the episode runs, so a trace exists at every point:
    the runner can take a snapshot of a run that failed, was cut off, or was abandoned by
    the watchdog while its thread is still stuck in a request. Thread-safe.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._steps: list[TraceStep] = []
        self._usage = TokenUsage()
        self._state = EnvironmentState()
        self._scenario_id = ""
        self._agent_id = ""
        self._model_id: str | None = None
        self._seed = 0
        self._started = time.perf_counter()
        self._context: calls.CallContext | None = None
        self._begun = False

    def begin(self, scenario_id: str, agent: Agent, seed: int, state: EnvironmentState) -> None:
        with self._lock:
            self._scenario_id = scenario_id
            self._agent_id = agent.agent_id
            self._model_id = agent.model_id
            self._seed = seed
            self._state = state
            self._started = time.perf_counter()
            self._context = calls.current()  # the run's calls are recorded there
            self._begun = True

    def add_usage(self, usage: TokenUsage) -> None:
        with self._lock:
            self._usage = TokenUsage(
                input_tokens=self._usage.input_tokens + usage.input_tokens,
                output_tokens=self._usage.output_tokens + usage.output_tokens,
            )

    def add_step(self, step: TraceStep, state: EnvironmentState) -> None:
        with self._lock:
            self._steps.append(step)
            self._state = state

    def partial(self) -> Trace | None:
        """The trace of a run that did not finish (infra error, spending cap, Ctrl+C,
        abandoned by the watchdog): the steps so far, every model call, and the call still
        waiting for a response, if any. None if the episode never started."""
        if not self._begun:
            return None
        return self.snapshot(in_flight=True)

    def snapshot(self, end: EndReason | None = None, *, in_flight: bool = False) -> Trace:
        """The trace so far. `end` is set only for an episode that ended as an agent
        outcome; a partial trace has none."""
        with self._lock:
            return Trace(
                scenario_id=self._scenario_id,
                agent_id=self._agent_id,
                model_id=self._model_id,
                seed=self._seed,
                steps=tuple(self._steps),
                final_answer=self._state.final_summary,
                final_state=self._state,
                unmatched_questions=self._state.unmatched_questions,
                token_usage=self._usage,
                latency_s=time.perf_counter() - self._started,
                end_reason=end,
                llm_calls=self._context.recorded(in_flight=in_flight) if self._context else (),
            )


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def run_episode(
    agent: Agent,
    scenario: Scenario,
    *,
    patient: PatientSimulator | None = None,
    seed: int = 0,
    recorder: EpisodeRecorder | None = None,
) -> Trace:
    recorder = recorder or EpisodeRecorder()
    env = Environment(scenario, patient)
    recorder.begin(scenario.id, agent, seed, env.state)
    agent.start(TaskBrief.from_scenario(scenario), env.tool_schemas())
    observation: Observation | None = None
    stop_reason: str | None = None

    # The environment's turn limit bounds this loop.
    while not env.done:
        started_at = _now()
        agent_step = agent.step(observation)
        recorder.add_usage(agent_step.usage)
        if agent_step.tool_call is None:
            recorder.add_step(
                TraceStep(
                    turn=env.state.turn,
                    agent_message=agent_step.message,
                    llm_call=agent_step.llm_call,
                    started_at=started_at,
                ),
                env.state,
            )
            stop_reason = agent_step.stop_reason
            break
        before = env.state
        observation = env.step(agent_step.tool_call)
        recorder.add_step(
            TraceStep(
                turn=env.state.turn,
                agent_message=agent_step.message,
                tool_call=agent_step.tool_call,
                tool_result=observation,
                state_diff=diff_states(before, env.state),
                llm_call=agent_step.llm_call,
                started_at=started_at,
            ),
            env.state,
        )

    return recorder.snapshot(end_reason(env.state.status, stop_reason, env.state))
