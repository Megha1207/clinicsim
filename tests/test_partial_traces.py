"""Runs that do not finish keep a partial trace: their steps, their model calls, and the
call they were stuck in. They are stored for debugging and never evaluated or counted."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from sqlmodel import Session

from clinicsim.agents import registry
from clinicsim.agents.registry import AgentSpec
from clinicsim.analytics import load_run_facts
from clinicsim.llm import LLMResponse, Message
from clinicsim.llm.budget import BudgetExceeded
from clinicsim.llm.calls import RunTimeout
from clinicsim.runner.experiment import plan_jobs, plan_resume, run_jobs
from clinicsim.scenarios import load_all
from clinicsim.storage import (
    create_experiment,
    latest_evaluation,
    list_runs,
    load_trace,
    make_engine,
)
from tests.fakes import FakeChatModel, one_call_per_reply

EASY = {b.scenario.id: b for b in load_all()}["easy-control"]
FLASH = "gemini/gemini-3.8-flash"


@pytest.fixture
def session(tmp_path: Path) -> Session:
    return Session(make_engine(f"sqlite:///{tmp_path / 'p.db'}"))


class FailsAfter(FakeChatModel):
    """Answers `n` calls with the perfect script, then raises `error` on every call."""

    def __init__(self, n: int, error: Exception) -> None:
        super().__init__(one_call_per_reply(EASY.perfect.calls())[:n], "gemini-3.8-flash")
        self.n = n
        self.error = error

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        if len(self.requests) >= self.n:
            self.requests.append({})
            raise self.error
        return super().complete(system, messages, tools)


class Hangs(FakeChatModel):
    """Answers `n` calls, then blocks until released (ignoring any timeout)."""

    def __init__(self, n: int) -> None:
        super().__init__(one_call_per_reply(EASY.perfect.calls())[:n], "gemini-3.8-flash")
        self.n = n
        self.entered = threading.Event()
        self.release = threading.Event()

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        if len(self.requests) >= self.n:
            self.entered.set()
            self.release.wait()
            raise RuntimeError("released at the end of the test")
        return super().complete(system, messages, tools)


@pytest.fixture
def use_model(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    models: list[Any] = []

    def use(model: Any) -> None:
        models.append(model)
        monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: model)

    yield use
    for m in models:
        if isinstance(m, Hangs):
            m.release.set()


def jobs(k: int = 1) -> list[Any]:
    return plan_jobs([AgentSpec("tool_using", FLASH, "low")], [EASY], k=k)


def test_an_infra_error_mid_run_keeps_the_steps_and_the_failed_call(
    session: Session, use_model: Any
) -> None:
    use_model(FailsAfter(2, RunTimeout("run exceeded its 900s wall-clock limit")))
    [stored] = run_jobs(session, jobs())
    assert (stored.outcome.status, stored.outcome.error_kind) == ("infra_error", "timeout")
    assert stored.evaluation is None and latest_evaluation(session, stored.run_id) is None

    trace = load_trace(session, stored.run_id)
    assert len(trace.steps) == 2 and trace.end_reason is None
    assert [c.error is None for c in trace.llm_calls] == [True, True, False]
    assert "wall-clock" in (trace.llm_calls[-1].error or "")
    assert trace.token_usage.input_tokens == 200  # the two answered calls
    [run] = list_runs(session)
    assert run.input_tokens == 200 and run.end_reason is None


def test_a_run_cut_off_by_the_budget_keeps_its_trace(session: Session, use_model: Any) -> None:
    use_model(FailsAfter(3, BudgetExceeded("spending cap of $0.00 reached")))
    [stored] = run_jobs(session, jobs())
    assert (stored.outcome.status, stored.outcome.error_kind) == ("incomplete", "budget")
    assert len(load_trace(session, stored.run_id).steps) == 3


def test_an_abandoned_run_keeps_the_call_it_was_stuck_in(session: Session, use_model: Any) -> None:
    model = Hangs(2)
    use_model(model)
    [stored] = run_jobs(session, jobs(), run_timeout=0.3, watchdog_grace=0.2)
    assert (stored.outcome.status, stored.outcome.error_kind) == ("infra_error", "timeout")
    trace = load_trace(session, stored.run_id)
    assert len(trace.steps) == 2
    stuck = trace.llm_calls[-1]
    assert stuck.index == 3 and stuck.error and "no response" in stuck.error
    assert stuck.latency_s >= 0.3


def test_ctrl_c_keeps_the_trace_of_the_run_in_progress(session: Session, use_model: Any) -> None:
    import _thread

    model = Hangs(1)
    use_model(model)

    def interrupt() -> None:
        if model.entered.wait(30):
            _thread.interrupt_main()

    threading.Thread(target=interrupt, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        run_jobs(session, jobs(), run_timeout=None)
    [run] = list_runs(session)
    assert (run.status, run.error_kind) == ("incomplete", "interrupted")
    assert run.id is not None
    trace = load_trace(session, run.id)
    assert len(trace.steps) == 1
    assert trace.llm_calls[-1].error and "no response" in trace.llm_calls[-1].error


def test_partial_runs_stay_out_of_the_metrics_and_are_still_retried(
    session: Session, use_model: Any
) -> None:
    use_model(FailsAfter(2, RunTimeout("too slow")))
    experiment_id = create_experiment(
        session, name="p", k=1, agents=["tool_using"], scenario_ids=[EASY.scenario.id]
    )
    [stored] = run_jobs(session, jobs(), experiment_id=experiment_id)
    [fact] = load_run_facts(session, experiment_ids=[experiment_id])
    assert fact.task_success is None and not fact.evaluated
    plan = plan_resume(session, experiment_id, jobs())
    assert [job.replaces for job in plan.jobs] == [stored.run_id]
