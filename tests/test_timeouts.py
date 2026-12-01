"""Timeouts, progress output, Ctrl+C and `clinicsim ping`, with fake clients (no network)."""

from __future__ import annotations

import _thread
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from sqlmodel import Session, select
from typer.testing import CliRunner

from clinicsim import cli, config
from clinicsim.agents import AgentSpec, registry
from clinicsim.llm import LLMResponse, UserText, infra_error_kind, make_chat_model
from clinicsim.llm.calls import (
    REQUEST_TIMEOUT_SECONDS,
    CallContext,
    CallEvent,
    RunTimeout,
    call_context,
)
from clinicsim.llm.openai_compat_model import ENDPOINTS, OpenAICompatChatModel
from clinicsim.llm.pacing import RateLimiter
from clinicsim.runner.experiment import execute, plan_jobs, run_jobs
from clinicsim.runner.progress import ProgressPrinter, format_event
from clinicsim.scenarios import load_all
from clinicsim.storage import list_runs, make_engine
from clinicsim.storage.tables import ExperimentRow

from .fakes import FakeChatModel, one_call_per_reply
from .test_openai_compat import Completions, completion, server_error

BUNDLES = load_all()
BY_ID = {b.scenario.id: b for b in BUNDLES}
EASY = BY_ID["easy-control"]
FLASH = "gemini/gemini-3.8-flash"
REQUEST = httpx2.Request("POST", "https://example.invalid")


@pytest.fixture
def session(tmp_path: Path) -> Session:
    return Session(make_engine(f"sqlite:///{tmp_path / 'test.db'}"))


class HangingCompletions:
    """`client.chat.completions` whose `create` never returns and ignores its timeout, like
    the Gemini request that was accepted and never answered."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.release = threading.Event()
        self.entered = threading.Event()  # set once a request is in flight

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        self.entered.set()
        self.release.wait()
        raise RuntimeError("released at the end of the test")


class SlowCompletions:
    """Honours the timeout it is given, as the SDK does: waits it out, then raises."""

    def __init__(self) -> None:
        self.timeouts: list[float] = []

    def create(self, **kwargs: Any) -> Any:
        timeout = kwargs["timeout"].read
        self.timeouts.append(timeout)
        time.sleep(timeout)
        raise openai.APITimeoutError(request=REQUEST)


def flash(completions: Any, slept: list[float] | None = None) -> OpenAICompatChatModel:
    record = slept if slept is not None else []
    return OpenAICompatChatModel(
        ENDPOINTS["gemini"],
        "gemini-3.8-flash",
        reasoning_effort="low",
        client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        sleep=record.append,
    )


@pytest.fixture
def hanging(monkeypatch: pytest.MonkeyPatch) -> Iterator[HangingCompletions]:
    completions = HangingCompletions()
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: flash(completions))
    yield completions
    completions.release.set()  # let abandoned daemon threads finish


def jobs(k: int = 1) -> list[Any]:
    return plan_jobs([AgentSpec("tool_using", FLASH, "low")], [EASY], k=k)


# --- Explicit HTTP timeouts ------------------------------------------------------------------


def test_every_request_has_an_explicit_timeout() -> None:
    rec = Completions(completion("a"), completion("b"))
    model = flash(rec)
    model.complete("s", [UserText("x")], [])
    timeout = rec.calls[0]["timeout"]
    assert isinstance(timeout, httpx2.Timeout)
    assert timeout.read == REQUEST_TIMEOUT_SECONDS and timeout.connect == 10.0
    # Within a run, a request never outlives the run's deadline.
    with call_context(CallContext("r", deadline=time.monotonic() + 5.0)):
        model.complete("s", [UserText("x")], [])
    assert 4.0 < rec.calls[1]["timeout"].read <= 5.0


def test_sdk_clients_are_built_with_explicit_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "test-key-not-real")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_testkeynotreal0123456789")
    for spec, effort in [
        (FLASH, "low"),
        ("groq/openai/gpt-oss-120b", "low"),
        ("openai/gpt-5.5", "low"),
        ("anthropic/claude-opus-5-5", None),
    ]:
        model: Any = make_chat_model(spec, reasoning_effort=effort)
        timeout = model._client.timeout
        assert timeout.read == REQUEST_TIMEOUT_SECONDS, spec  # not the SDK's 600 s
        assert timeout.connect == 10.0, spec


# --- Per-run wall-clock limit ----------------------------------------------------------------


def test_a_hanging_client_hits_the_run_timeout(
    session: Session, hanging: HangingCompletions
) -> None:
    started = time.monotonic()
    stored = run_jobs(session, jobs(k=2), run_timeout=0.3, watchdog_grace=0.2)
    assert time.monotonic() - started < 5  # not 600 s per read
    assert [(s.outcome.status, s.outcome.error_kind) for s in stored] == [
        ("infra_error", "timeout"),
        ("infra_error", "timeout"),
    ]
    assert "wall-clock limit" in (stored[0].outcome.error or "")
    runs = list_runs(session)
    assert [(r.status, r.error_kind) for r in runs] == [("infra_error", "timeout")] * 2
    # The stuck threads were abandoned as daemons: they cannot hold up the exit.
    stuck = [t for t in threading.enumerate() if t.name.startswith("run-")]
    assert stuck and all(t.daemon for t in stuck)


def test_a_slow_request_is_cut_to_the_deadline_without_the_watchdog(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    completions = SlowCompletions()
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: flash(completions))
    started = time.monotonic()
    [stored] = run_jobs(session, jobs(), run_timeout=0.5, watchdog_grace=60)
    assert time.monotonic() - started < 3
    assert completions.timeouts and completions.timeouts[0] <= 0.5  # clipped, not 120 s
    assert (stored.outcome.status, stored.outcome.error_kind) == ("infra_error", "timeout")
    assert "wall-clock limit" in (stored.outcome.error or "")


def test_retry_waits_that_would_pass_the_deadline_end_the_run() -> None:
    slept: list[float] = []
    model = flash(Completions(server_error(), completion("ok")), slept)
    with (
        call_context(CallContext("r", deadline=time.monotonic() + 1.0, limit_s=1.0)),
        pytest.raises(RunTimeout) as caught,
    ):
        model.complete("s", [UserText("x")], [])
    assert slept == []  # the 4 s wait was never started
    assert infra_error_kind(caught.value) == "timeout"


def test_rate_limit_waits_are_reported_and_bounded_by_the_deadline() -> None:
    now = [0.0]
    slept: list[float] = []
    limiter = RateLimiter(1, clock=lambda: now[0], sleep=slept.append)
    events: list[CallEvent] = []
    limiter.acquire()
    with (
        call_context(CallContext("r", deadline=time.monotonic() + 5.0, on_event=events.append)),
        pytest.raises(RunTimeout),
    ):
        limiter.acquire()  # would wait 60 s; the run has 5 s left
    assert slept == []
    assert [(e.kind, e.wait_s) for e in events] == [("wait", 60.0)]


# --- Progress output -------------------------------------------------------------------------


def test_one_event_per_call_with_latency_and_tokens(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = one_call_per_reply(EASY.perfect.calls())
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: FakeChatModel(calls, "m"))
    events: list[CallEvent] = []
    [stored] = run_jobs(
        session,
        plan_jobs([AgentSpec("tool_using", "fake/m")], [EASY], k=1),
        on_event=events.append,
    )
    assert events[0].kind == "start"
    made = [e for e in events if e.kind == "call"]
    assert [e.call for e in made] == list(range(1, len(made) + 1))
    assert all(e.usage is not None and e.usage.input_tokens == 100 for e in made)
    assert all(e.latency_s is not None and e.model == "fake/m" for e in made)
    assert all(e.run == "run 1/1 tool_using:m easy-control #0" for e in events)
    assert stored.outcome.calls == len(made) and stored.outcome.elapsed_s is not None


def test_retries_are_reported_with_the_error_and_wait() -> None:
    slept: list[float] = []
    model = flash(Completions(server_error(), completion("ok")), slept)
    events: list[CallEvent] = []
    with call_context(CallContext("r", model=FLASH, on_event=events.append)):
        model.complete("s", [UserText("x")], [])
    [retry] = events
    assert retry.kind == "retry" and retry.wait_s == 4.0 and slept == [4.0]
    assert retry.error is not None and "HTTP 500" in retry.error


def test_progress_lines() -> None:
    from clinicsim.core.trace import TokenUsage

    def event(kind: Any, **values: Any) -> CallEvent:
        run = "run 2/12 tool_using:gemini-3.8-flash easy-control #0"
        return CallEvent(kind, run=run, model=FLASH, call=3, **values)

    ok = event("call", latency_s=2.41, usage=TokenUsage(input_tokens=1234, output_tokens=56))
    line = format_event(ok, now=lambda: 0)
    assert "[run 2/12 tool_using:gemini-3.8-flash easy-control #0] call 3" in line
    assert FLASH in line and "2.4s" in line and "1,234 in / 56 out tokens" in line
    retry = event("retry", latency_s=2.6, error="HTTP 503", wait_s=4.0)
    assert "HTTP 503; retrying in 4s" in format_event(retry)
    failed = event("call", latency_s=1.0, error="RunTimeout: limit")
    assert "FAILED after 1.0s: RunTimeout: limit" in format_event(failed)
    assert "waiting 12s for the --rpm limit" in format_event(event("wait", wait_s=12))
    printed: list[str] = []
    ProgressPrinter(printed.append, quiet=True)(ok)
    assert printed == []


def test_cli_prints_call_lines_unless_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = one_call_per_reply(EASY.perfect.calls())
    monkeypatch.setattr(
        registry, "make_chat_model", lambda spec, **_: FakeChatModel(list(calls), "m")
    )
    args = ["run", "--agent", "tool_using", "--model", "fake/m", "--scenario", "easy-control"]
    db = ["--db", f"sqlite:///{tmp_path / 'cli.db'}"]
    loud = CliRunner().invoke(cli.app, [*args, *db])
    assert loud.exit_code == 0, loud.output
    assert "] started" in loud.output and "] call 1 fake/m:" in loud.output
    assert "in / 10 out tokens" in loud.output
    quiet = CliRunner().invoke(cli.app, [*args, *db, "--quiet"])
    assert quiet.exit_code == 0, quiet.output
    assert "] call 1" not in quiet.output and "pass" in quiet.output and "calls," in quiet.output


# --- Ctrl+C ----------------------------------------------------------------------------------


def interrupt_when_hung(hanging: HangingCompletions, timeout: float = 30.0) -> threading.Thread:
    """Simulate Ctrl+C: raise KeyboardInterrupt in the main thread once a request is stuck.

    Waiting for the request (rather than a fixed delay) guarantees the run has started and
    its Ctrl+C handler is installed, however slow the machine is.
    """

    def fire() -> None:
        if hanging.entered.wait(timeout):
            _thread.interrupt_main()

    thread = threading.Thread(target=fire, daemon=True)
    thread.start()
    return thread


def test_ctrl_c_saves_the_run_in_progress_as_incomplete(
    session: Session, hanging: HangingCompletions
) -> None:
    started = time.monotonic()
    interrupt_when_hung(hanging)
    with pytest.raises(KeyboardInterrupt):
        run_jobs(session, jobs(k=3), run_timeout=None)
    assert time.monotonic() - started < 3  # no wait for the stuck worker thread
    [run] = list_runs(session)  # the two jobs never started are not stored
    assert (run.status, run.error_kind) == ("incomplete", "interrupted")
    assert len(hanging.calls) == 1  # no call after the interrupt


def test_a_stop_request_ends_the_run_before_its_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeChatModel(one_call_per_reply(EASY.perfect.calls()), "m")
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: model)
    stop = threading.Event()
    stop.set()
    [job] = plan_jobs([AgentSpec("tool_using", "fake/m")], [EASY], k=1)
    outcome = execute(job, stop=stop)
    assert (outcome.status, outcome.error_kind) == ("incomplete", "interrupted")
    assert model.requests == []


def test_cli_experiment_ctrl_c_marks_it_interrupted(
    tmp_path: Path, hanging: HangingCompletions
) -> None:
    db = f"sqlite:///{tmp_path / 'exp.db'}"
    interrupt_when_hung(hanging)
    result = CliRunner().invoke(
        cli.app,
        [
            "experiment",
            "--models",
            FLASH,
            "--agents",
            "tool_using",
            "--reasoning-effort",
            "low",
            "--no-judge",
            "--scenarios",
            "easy-control,allergy-in-notes",
            "--k",
            "1",
            "--workers",
            "1",
            "--db",
            db,
            "--reports",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 130, result.output
    assert "interrupted (Ctrl+C)" in result.output and "rerun the same command" in result.output
    with Session(make_engine(db)) as session:
        [run] = list_runs(session)
        assert (run.status, run.error_kind) == ("incomplete", "interrupted")
        [exp] = session.exec(select(ExperimentRow)).all()
        assert exp.status == "interrupted"
    assert "**interrupted** (Ctrl+C)" in (tmp_path / "experiment-1.md").read_text()


# --- clinicsim ping --------------------------------------------------------------------------


def test_ping_prints_the_reply_and_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeChatModel([LLMResponse(text="pong")], "gemini-3.8-flash")
    monkeypatch.setattr(cli, "make_chat_model", lambda spec, **_: fake)
    result = CliRunner().invoke(cli.app, ["ping", "--model", FLASH])
    assert result.exit_code == 0, result.output
    assert "Reply: pong" in result.output and "Latency:" in result.output
    assert "not sent (provider default)" in result.output
    assert fake.requests[0]["tools"] == []


def test_ping_prints_the_exact_error(monkeypatch: pytest.MonkeyPatch) -> None:
    response = httpx2.Response(503, request=REQUEST)
    error = openai.InternalServerError(
        "overloaded",
        response=response,
        body={"error": {"status": "UNAVAILABLE", "message": "The model is overloaded."}},
    )
    model = flash(Completions(*[error] * 10))
    monkeypatch.setattr(cli, "make_chat_model", lambda spec, **_: model)
    result = CliRunner().invoke(cli.app, ["ping", "--model", FLASH])
    assert result.exit_code == 1
    assert "retrying in 4s" in result.output  # each attempt is shown
    assert "FAILED after" in result.output and "(unavailable)" in result.output
    assert "HTTP 503 - UNAVAILABLE - The model is overloaded." in result.output


def test_ping_reports_config_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)
    result = CliRunner().invoke(cli.app, ["ping", "--model", FLASH])
    assert result.exit_code == 2 and "GEMINI_API_KEY" in result.output


def test_ping_without_an_effort_sends_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    model: Any = make_chat_model(FLASH, require_effort=False)
    assert model.reasoning_effort is None
    rec = Completions(completion("pong"))
    model._client = SimpleNamespace(chat=SimpleNamespace(completions=rec))
    model.complete("s", [UserText("x")], [])
    assert "reasoning_effort" not in rec.calls[0]
