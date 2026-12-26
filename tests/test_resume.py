"""Resuming experiments, the circuit breaker, 5xx retries and error-message hygiene.

No API calls: provider errors are built by hand and models are fakes.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from sqlmodel import Session, select
from typer.testing import CliRunner

from clinicsim.agents import AgentSpec, registry
from clinicsim.cli import app
from clinicsim.core import ToolCall
from clinicsim.llm import LLMResponse, UserText, describe_error, infra_error_kind
from clinicsim.llm.errors import MAX_ERROR_CHARS, clean_error
from clinicsim.llm.openai_compat_model import ENDPOINTS, OpenAICompatChatModel
from clinicsim.runner.experiment import (
    CircuitBreaker,
    RunOutcome,
    plan_jobs,
    plan_resume,
    run_jobs,
)
from clinicsim.scenarios import load_all
from clinicsim.storage import create_experiment, list_runs, make_engine, save_run
from clinicsim.storage.tables import ExperimentRow, RunRow
from tests.fakes import handoff

from .fakes import FakeChatModel, reply

BUNDLES = load_all()
BY_ID = {b.scenario.id: b for b in BUNDLES}
FAKE_KEY = "AIzaSyD-fake-key-for-tests-0123456789abcd"


def status_error(
    cls: type[openai.APIStatusError],
    code: int,
    body: Any = None,
    headers: dict[str, str] | None = None,
) -> openai.APIStatusError:
    request = httpx2.Request("POST", f"https://example.invalid/v1/chat?key={FAKE_KEY}")
    response = httpx2.Response(code, request=request, headers=headers or {})
    return cls(f"Error code: {code}", response=response, body=body)


def overloaded() -> openai.APIStatusError:
    """What Gemini sends for an overloaded model: a JSON *list* body, which the SDK leaves out
    of its message (the message is just "Error code: 503")."""
    body = [
        {
            "error": {
                "code": 503,
                "message": "The model is overloaded. Please try again later.",
                "status": "UNAVAILABLE",
            }
        }
    ]
    return status_error(openai.InternalServerError, 503, body)


def daily_quota() -> openai.APIStatusError:
    body = [
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ],
                    },
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "21s"},
                ],
            }
        }
    ]
    return status_error(openai.RateLimitError, 429, body)


# --- Classification --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (overloaded(), "unavailable"),
        (status_error(openai.InternalServerError, 500), "api_error"),
        (daily_quota(), "quota"),  # the retry hint is short, but the quota is per day
        (status_error(openai.RateLimitError, 429, headers={"retry-after": "3600"}), "quota"),
        (
            status_error(openai.RateLimitError, 429, {"code": "insufficient_quota"}),
            "quota",
        ),
        (status_error(openai.RateLimitError, 429, headers={"retry-after": "5"}), "rate_limit"),
        (status_error(openai.BadRequestError, 400), "api_error"),
    ],
)
def test_outages_are_told_apart_from_passing_errors(error: Exception, kind: str) -> None:
    assert infra_error_kind(error) == kind


# --- 5xx retries in the Gemini adapter -------------------------------------------------------


class Completions:
    def __init__(self, *items: Any) -> None:
        self.items = list(items)
        self.calls = 0

    def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def gemini(*items: Any) -> tuple[OpenAICompatChatModel, Completions, list[float]]:
    completions = Completions(*items)
    client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})()})()
    slept: list[float] = []
    model = OpenAICompatChatModel(
        ENDPOINTS["gemini"],
        "gemini-3.8-flash",
        reasoning_effort="low",
        client=client,
        sleep=slept.append,
    )
    return model, completions, slept


def ok() -> Any:
    from openai.types.chat import ChatCompletion

    return ChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "gemini-3.8-flash",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                }
            ],
        }
    )


def test_a_503_outage_is_waited_out_for_about_two_minutes() -> None:
    model, calls, slept = gemini(*[overloaded()] * 4, ok())
    assert model.complete("s", [UserText("x")], []).text == "ok"
    assert slept == [4.0, 8.0, 16.0, 32.0] and calls.calls == 5

    model, calls, slept = gemini(*[overloaded()] * 6)
    with pytest.raises(openai.InternalServerError) as caught:
        model.complete("s", [UserText("x")], [])
    assert sum(slept) == 120.0 and calls.calls == 6
    assert infra_error_kind(caught.value) == "unavailable"


def test_a_503_retry_after_hint_is_honoured() -> None:
    hinted = status_error(openai.InternalServerError, 503, headers={"retry-after": "9"})
    model, _, slept = gemini(hinted, ok())
    model.complete("s", [UserText("x")], [])
    assert slept == [9.0]


@pytest.mark.parametrize(
    ("cls", "code"),
    [(openai.BadRequestError, 400), (openai.UnprocessableEntityError, 422)],
)
def test_400_type_errors_are_never_retried(cls: type[openai.APIStatusError], code: int) -> None:
    model, calls, slept = gemini(status_error(cls, code, {"message": "bad tool schema"}), ok())
    with pytest.raises(cls):
        model.complete("s", [UserText("x")], [])
    assert calls.calls == 1 and slept == []


@pytest.mark.parametrize(
    "error",
    [daily_quota(), status_error(openai.RateLimitError, 429, {"code": "insufficient_quota"})],
)
def test_an_exhausted_quota_is_never_retried(error: openai.APIStatusError) -> None:
    # daily_quota() carries a short 21 s retry hint, but the quota is per day.
    model, calls, slept = gemini(error, ok())
    with pytest.raises(openai.RateLimitError):
        model.complete("s", [UserText("x")], [])
    assert calls.calls == 1 and slept == []


# --- Error message hygiene -------------------------------------------------------------------


def test_the_stored_message_keeps_the_body_details_gemini_sends_as_a_list() -> None:
    message = describe_error(overloaded())
    assert message == (
        "InternalServerError: HTTP 503 - UNAVAILABLE - The model is overloaded. "
        "Please try again later."
    )
    assert "PerDay" in describe_error(daily_quota())  # names the exhausted quota


def test_an_empty_body_says_so() -> None:
    message = describe_error(status_error(openai.InternalServerError, 503, body=None))
    assert message == "InternalServerError: HTTP 503 - (no error details in the response body)"


def test_messages_are_trimmed_and_never_carry_headers_or_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "plain-env-key-value-123")
    body = {
        "message": (
            f"API key {FAKE_KEY} not valid; request to https://x.invalid/?key={FAKE_KEY}; "
            "Authorization: Bearer sk-proj-abcdefghijklmnopqrstuvwx; "
            "echoed: plain-env-key-value-123; " + "details " * 200
        )
    }
    headers = {"x-goog-api-key": "header-secret-1", "set-cookie": "session=cookie-secret-2"}
    message = describe_error(status_error(openai.BadRequestError, 400, body, headers))
    assert len(message) <= MAX_ERROR_CHARS
    for secret in (
        FAKE_KEY,
        "sk-proj",
        "plain-env-key-value-123",
        "header-secret-1",
        "cookie-secret-2",
    ):
        assert secret not in message
    assert "[redacted]" in message and message.endswith("…")


def test_save_run_cleans_any_error_it_is_given(tmp_path: Path) -> None:
    """Defence in depth: even a raw message passed straight to storage is cleaned."""
    with Session(make_engine(f"sqlite:///{tmp_path / 'e.db'}")) as session:
        run_id = save_run(
            session,
            scenario=BUNDLES[0].scenario,
            agent_id="a",
            model_id="m",
            trace=None,
            status="infra_error",
            error=f"key={FAKE_KEY} " + "x " * 500,
        )
        error = session.get(RunRow, run_id).error  # type: ignore[union-attr]
    assert error is not None and FAKE_KEY not in error and len(error) <= MAX_ERROR_CHARS
    assert clean_error("short and fine") == "short and fine"


# --- Resume ----------------------------------------------------------------------------------


class Switchable:
    """make_chat_model replacement: raises `error` while it is set, otherwise submits."""

    def __init__(self) -> None:
        self.error: Exception | None = None
        self.errors: dict[str, Exception] = {}  # by provider/model-id, over `error`
        self.calls = 0

    def __call__(self, spec: str, **_: Any) -> Any:
        outer = self

        class Model(FakeChatModel):
            def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
                outer.calls += 1
                error = outer.errors.get(spec, outer.error)
                if error is not None:
                    raise error
                return super().complete(*args, **kwargs)

        submit = reply(ToolCall(name="submit_final", arguments=handoff()))
        return Model([submit], spec.partition("/")[2])


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> Switchable:
    switch = Switchable()
    monkeypatch.setattr(registry, "make_chat_model", switch)
    return switch


def experiment(tmp_path: Path, *extra: str) -> Any:
    return CliRunner().invoke(
        app,
        [
            "experiment",
            "--agents", "tool_using,perfect",
            "--models", "fake/m",
            "--no-judge",
            "--scenarios", "easy-control",
            "--k", "2",
            "--workers", "1",
            "--db", f"sqlite:///{tmp_path / 'resume.db'}",
            "--reports", str(tmp_path),
            *extra,
        ],
    )  # fmt: skip


def stored(tmp_path: Path) -> tuple[list[ExperimentRow], list[RunRow]]:
    with Session(make_engine(f"sqlite:///{tmp_path / 'resume.db'}")) as session:
        experiments = list(session.exec(select(ExperimentRow)).all())
        return experiments, list_runs(session)


def test_rerunning_the_same_command_retries_infra_errors_and_keeps_the_old_attempts(
    tmp_path: Path, models: Switchable
) -> None:
    # First invocation: the LLM agent's two runs hit a passing rate limit.
    models.error = status_error(openai.RateLimitError, 429, headers={"retry-after": "1"})
    first = experiment(tmp_path)
    assert first.exit_code == 0, first.output
    assert "2 runs ended as infra errors. Rerun the same command" in first.output
    _, runs = stored(tmp_path)
    assert sorted(r.status for r in runs) == ["completed", "completed", "infra_error"] * 1 + [
        "infra_error"
    ]

    # Same command again, provider healthy: only the two failed runs are executed.
    models.error, models.calls = None, 0
    second = experiment(tmp_path)
    assert second.exit_code == 0, second.output
    assert "Resuming experiment 1" in second.output
    assert "keeping 2 completed; retrying 2 (2 infra_error" in second.output
    assert models.calls == 2  # the scripted runs were not re-executed

    experiments, runs = stored(tmp_path)
    assert len(experiments) == 1 and experiments[0].status == "completed"
    old = [r for r in runs if r.superseded_by is not None]
    current = [r for r in runs if r.superseded_by is None]
    assert len(runs) == 6
    assert [r.status for r in old] == ["infra_error", "infra_error"]  # kept for the record
    assert {r.superseded_by for r in old} == {
        r.id for r in current if r.agent_id.startswith("tool")
    }
    assert all(r.status == "completed" for r in current) and len(current) == 4

    report = (tmp_path / "experiment-1.md").read_text()
    assert "- Runs: 4 (0 infra errors, 0 incomplete); 2 earlier failed attempts were retried" in (
        report
    )
    assert "Earlier attempts that failed and were retried" in report

    # A third time there is nothing left to do; --fresh starts a new experiment.
    third = experiment(tmp_path)
    assert third.exit_code == 0 and "nothing to do" in third.output
    assert models.calls == 2
    assert experiment(tmp_path, "--fresh").exit_code == 0
    assert len(stored(tmp_path)[0]) == 2


def test_a_different_configuration_is_a_new_experiment(tmp_path: Path, models: Switchable) -> None:
    assert experiment(tmp_path).exit_code == 0
    assert experiment(tmp_path, "--seed", "5").exit_code == 0
    # Execution settings are not part of the configuration: this one resumes (nothing to do).
    result = experiment(tmp_path, "--rpm", "30", "--max-cost", "0")
    assert "nothing to do" in result.output, result.output
    assert len(stored(tmp_path)[0]) == 2


def test_plan_resume_retries_infra_error_and_incomplete_and_starts_missing_runs(
    tmp_path: Path,
) -> None:
    spec = AgentSpec("perfect")
    jobs = plan_jobs([spec], [BY_ID["easy-control"]], k=4)
    scenario = BY_ID["easy-control"].scenario
    with Session(make_engine(f"sqlite:///{tmp_path / 'p.db'}")) as session:
        exp = create_experiment(session, name="t", k=4, agents=[spec.label], scenario_ids=["x"])
        [done] = run_jobs(session, jobs[:1], experiment_id=exp)
        failed = save_run(
            session, scenario=scenario, agent_id=spec.label, model_id=None, trace=None,
            repeat=1, status="infra_error", error_kind="unavailable", experiment_id=exp,
        )  # fmt: skip
        cut = save_run(
            session, scenario=scenario, agent_id=spec.label, model_id=None, trace=None,
            repeat=2, status="incomplete", error_kind="budget", experiment_id=exp,
        )  # fmt: skip
        plan = plan_resume(session, exp, jobs)
        assert plan.done == 1
        assert [(j.repeat, j.replaces) for j in plan.jobs] == [(1, failed), (2, cut), (3, None)]
        assert plan.retries == {"infra_error": 1, "incomplete": 1}

        run_jobs(session, plan.jobs, experiment_id=exp)
        assert plan_resume(session, exp, jobs).jobs == []
        assert len(list_runs(session, experiment_id=exp, current=False)) == 2
        with pytest.raises(ValueError, match="only failed runs are retried"):
            save_run(
                session, scenario=scenario, agent_id=spec.label, model_id=None, trace=None,
                status="infra_error", supersedes=done.run_id,
            )  # fmt: skip


# --- Circuit breaker -------------------------------------------------------------------------


def outcome(model: str | None, status: str, kind: str | None = None) -> RunOutcome:
    [job] = plan_jobs([AgentSpec("tool_using", model) if model else AgentSpec("perfect")],
                      BUNDLES[:1], k=1)  # fmt: skip
    return RunOutcome(job, job.spec.label, None, None, status, kind, f"{kind} error")


def test_the_breaker_counts_consecutive_outages_per_model() -> None:
    breaker = CircuitBreaker(threshold=3)
    for _ in range(2):
        assert not breaker.record(outcome("fake/a", "infra_error", "unavailable"))
    assert not breaker.record(outcome("fake/b", "infra_error", "unavailable"))  # other model
    assert not breaker.record(outcome(None, "completed"))  # scripted agents never count
    assert not breaker.record(outcome("fake/a", "incomplete", "budget"))  # neither way
    assert breaker.record(outcome("fake/a", "infra_error", "unavailable"))
    assert breaker.tripped is not None and breaker.tripped.model == "fake/a"
    assert "503 Service Unavailable" in breaker.tripped.describe()


def test_any_other_outcome_resets_the_count() -> None:
    breaker = CircuitBreaker(threshold=2)
    breaker.record(outcome("fake/a", "infra_error", "unavailable"))
    breaker.record(outcome("fake/a", "infra_error", "rate_limit"))  # a passing 429
    breaker.record(outcome("fake/a", "infra_error", "unavailable"))
    breaker.record(outcome("fake/a", "completed"))
    assert not breaker.record(outcome("fake/a", "infra_error", "unavailable"))
    assert breaker.tripped is None


def test_an_exhausted_quota_stops_only_its_model_at_once() -> None:
    breaker = CircuitBreaker(threshold=3)
    assert not breaker.record(outcome("fake/a", "infra_error", "quota"))
    assert breaker.tripped is None  # the experiment goes on...
    assert breaker.exhausted == {"fake/a": "quota error"}
    assert breaker.skips(outcome("fake/a", "completed").job)  # ...without fake/a
    assert not breaker.skips(outcome("fake/b", "completed").job)
    assert not breaker.skips(outcome(None, "completed").job)
    # Runs of fake/a still in flight that fail the same way change nothing.
    for _ in range(3):
        assert not breaker.record(outcome("fake/a", "infra_error", "quota"))
    assert breaker.tripped is None


def test_the_breaker_stops_the_runner_before_every_run_is_spent(
    tmp_path: Path, models: Switchable
) -> None:
    models.error = overloaded()
    jobs = plan_jobs([AgentSpec("tool_using", "fake/m")], BUNDLES[:1], k=10)
    breaker = CircuitBreaker(threshold=3)
    with Session(make_engine(f"sqlite:///{tmp_path / 'b.db'}")) as session:
        done = run_jobs(session, jobs, workers=1, breaker=breaker)
    assert breaker.tripped is not None
    assert len(done) == 3  # one worker: nothing was in flight when it tripped
    assert all(d.outcome.error_kind == "unavailable" for d in done)


def test_a_paused_experiment_says_why_and_resumes_later(tmp_path: Path, models: Switchable) -> None:
    models.error = overloaded()
    result = experiment(tmp_path, "--k", "5", "--stop-after-outages", "2")
    assert result.exit_code == 3, result.output
    flat = " ".join(result.output.split())
    assert "Experiment 1 paused by the circuit breaker: fake/m failed 2 runs in a row" in flat
    assert "503 Service Unavailable" in flat
    assert "Rerun the same command later to resume" in flat

    experiments, runs = stored(tmp_path)
    assert experiments[0].status == "paused"
    assert len([r for r in runs if r.status == "infra_error"]) == 2  # not all five
    report = (tmp_path / "experiment-1.md").read_text()
    assert "paused**: circuit breaker: fake/m failed 2 runs in a row" in report

    models.error = None
    resumed = experiment(tmp_path, "--k", "5", "--stop-after-outages", "2")
    assert resumed.exit_code == 0, resumed.output
    assert "Resuming experiment 1 (status paused" in resumed.output
    experiments, runs = stored(tmp_path)
    assert experiments[0].status == "completed"
    current = [r for r in runs if r.superseded_by is None]
    assert len(current) == 10 and all(r.status == "completed" for r in current)


def test_an_exhausted_quota_stops_that_models_runs_and_prints_the_resume_command(
    tmp_path: Path, models: Switchable
) -> None:
    models.errors["fake/m"] = daily_quota()
    args = ("--models", "fake/m,fake/n", "--k", "3")
    result = experiment(tmp_path, *args, "--fresh")
    assert result.exit_code == 3, result.output
    flat = " ".join(result.output.split())
    assert "Stopped fake/m: 429 with an exhausted quota" in flat and "PerDayPerProject" in flat
    assert "Its 3 unfinished runs were stopped instead of failing one by one" in flat
    assert "Experiment 1 paused with 3 runs not finished" in flat

    experiments, runs = stored(tmp_path)
    assert experiments[0].status == "paused"
    assert "Stopped fake/m" in (experiments[0].stop_reason or "")
    report = (tmp_path / "experiment-1.md").read_text()
    assert "- Status: **paused**: Stopped fake/m: 429 with an exhausted quota" in report
    by_model = [(r.model_id, r.status) for r in runs]
    assert by_model.count(("m", "infra_error")) == 1  # one call, then fake/m stopped
    assert by_model.count(("n", "completed")) == 3  # the other model carried on
    assert models.calls == 4

    # The printed command (minus --fresh) resumes the same experiment.
    [command] = [line.strip() for line in result.output.splitlines() if "uv run" in line]
    words = shlex.split(command)
    assert words[:4] == ["uv", "run", "clinicsim", "experiment"] and "--fresh" not in words
    assert "--models fake/m,fake/n" in command and "--no-judge" in command
    models.errors.clear()
    resumed = CliRunner().invoke(app, words[3:])
    assert resumed.exit_code == 0, resumed.output
    assert "Resuming experiment 1 (status paused" in resumed.output
    experiments, runs = stored(tmp_path)
    assert len(experiments) == 1 and experiments[0].status == "completed"
    current = [r for r in runs if r.superseded_by is None]
    assert len(current) == 9 and all(r.status == "completed" for r in current)
