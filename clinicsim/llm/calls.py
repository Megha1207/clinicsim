"""Per-run call context: a wall-clock deadline, a stop flag and progress events.

The runner sets a `CallContext` on the worker thread for each run (and around each judge
call). Adapters read it to size every HTTP request's timeout (at most
REQUEST_TIMEOUT_SECONDS, never past the run's deadline) and to bound their retry and
rate-limit waits; `ObservedChatModel` reports one event per model call and records it as an
`LLMCall` (tokens, latency, cost, retries, the response) in `context.llm_calls`. Without a
context (e.g. in unit tests of an adapter), requests still get the fixed timeout and
nothing is reported or recorded.

A run that passes its deadline raises `RunTimeout` at its next call, retry or wait, and is
recorded as an infra_error of kind "timeout". A call that ignores its timeout altogether is
caught by the runner's watchdog instead.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from clinicsim.core.trace import LLMCall, TokenUsage
from clinicsim.llm.base import ChatModel, LLMResponse, Message
from clinicsim.llm.catalog import cost_of

# Every HTTP request gets an explicit timeout. The SDKs' own default is 600 s per read,
# which let one unanswered request block a run for half an hour with its retries.
REQUEST_TIMEOUT_SECONDS = 120.0
CONNECT_TIMEOUT_SECONDS = 10.0
# Waits shorter than this (e.g. a few ms of rate-limit spacing) are not reported.
MIN_REPORTED_WAIT_SECONDS = 1.0


class RunTimeout(RuntimeError):
    """The run passed its wall-clock limit. Recorded as infra_error, kind "timeout"."""


class RunCancelled(RuntimeError):
    """A stop was requested (Ctrl+C). The run is recorded as incomplete."""


EventKind = Literal["start", "call", "retry", "wait"]


@dataclass(frozen=True)
class CallEvent:
    """One progress event.

    start: a run began. call: a model call finished (`usage`) or failed for good (`error`).
    retry: an attempt failed and the adapter retries after `wait_s`. wait: the --rpm limiter
    holds the next request for `wait_s`.
    """

    kind: EventKind
    run: str  # which run, e.g. "run 3/12 easy-control #0"
    model: str | None
    call: int = 0  # 1-based model call within the run
    latency_s: float | None = None
    usage: TokenUsage | None = None
    error: str | None = None
    wait_s: float | None = None


EventSink = Callable[[CallEvent], None]


@dataclass
class CallContext:
    run: str
    model: str | None = None
    deadline: float | None = None  # on the `clock`, e.g. time.monotonic()
    limit_s: float | None = None  # the wall-clock limit, for messages
    stop: threading.Event | None = None
    on_event: EventSink | None = None
    clock: Callable[[], float] = time.monotonic
    role: Literal["agent", "judge"] = "agent"
    calls: int = 0
    llm_calls: list[LLMCall] = field(default_factory=list)  # every call made, in order
    retries: int = 0  # retried attempts within the call in progress
    # The call waiting for a response, if any: (index, model, started_at, monotonic start).
    in_flight: tuple[int, str, dt.datetime, float] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def remaining(self) -> float | None:
        return None if self.deadline is None else self.deadline - self.clock()

    def check(self, wait: float = 0.0) -> None:
        """Raise if a stop was requested, or if the run (after `wait` more seconds) would
        pass its deadline."""
        if self.stop is not None and self.stop.is_set():
            raise RunCancelled("stopped by the user (Ctrl+C)")
        remaining = self.remaining()
        if remaining is not None and remaining - wait <= 0:
            limit = f"{self.limit_s:.0f}s " if self.limit_s is not None else ""
            extra = f" (a {wait:.0f}s wait would pass it)" if wait > 0 and remaining > 0 else ""
            raise RunTimeout(f"run exceeded its {limit}wall-clock limit{extra}")

    def request_timeout(self) -> float:
        self.check()
        remaining = self.remaining()
        if remaining is None:
            return REQUEST_TIMEOUT_SECONDS
        return min(REQUEST_TIMEOUT_SECONDS, remaining)

    def next_call(self) -> int:
        with self._lock:
            self.calls += 1
            self.retries = 0
            return self.calls

    def recorded(self, *, in_flight: bool = False) -> tuple[LLMCall, ...]:
        """A snapshot, safe to take from another thread while the run goes on. With
        `in_flight`, a call still waiting for its response is included, marked as such:
        for a run that is being stopped or abandoned, that call is why."""
        with self._lock:
            done = tuple(self.llm_calls)
            waiting = self.in_flight
            retries = self.retries
        if not in_flight or waiting is None:
            return done
        index, model, started_at, started = waiting
        nothing = cost_of(model, TokenUsage())
        pending = LLMCall(
            index=index,
            role=self.role,
            model=model,
            started_at=started_at,
            latency_s=self.clock() - started,
            cost_usd=nothing.cost_usd,
            cost_basis=nothing.basis,
            retries=retries,
            error="no response: the call was still waiting when the run was stopped",
        )
        return (*done, pending)

    def _start_call(self, index: int, model: str, started_at: dt.datetime) -> None:
        with self._lock:
            self.in_flight = (index, model, started_at, self.clock())

    def _end_call(self, call: LLMCall) -> None:
        with self._lock:
            self.in_flight = None
            self.llm_calls.append(call)

    def emit(self, kind: EventKind, **values: Any) -> None:
        # Once stopped (Ctrl+C, or abandoned by the watchdog) a run is already recorded;
        # anything its thread does afterwards is not reported.
        if self.on_event is None or (self.stop is not None and self.stop.is_set()):
            return
        values.setdefault("model", self.model)
        values.setdefault("call", self.calls)
        self.on_event(CallEvent(kind=kind, run=self.run, **values))


_current: ContextVar[CallContext | None] = ContextVar("clinicsim_call_context", default=None)


def current() -> CallContext | None:
    return _current.get()


@contextmanager
def call_context(context: CallContext) -> Iterator[CallContext]:
    token = _current.set(context)
    try:
        yield context
    finally:
        _current.reset(token)


def request_timeout() -> float:
    """The timeout for the next HTTP request, in seconds."""
    context = current()
    return context.request_timeout() if context else REQUEST_TIMEOUT_SECONDS


def http_timeout(seconds: float | None = None) -> Any:
    """An httpx2 Timeout: `seconds` overall (default: request_timeout()), connect capped."""
    import httpx2

    total = request_timeout() if seconds is None else seconds
    return httpx2.Timeout(total, connect=min(CONNECT_TIMEOUT_SECONDS, total))


def before_retry(wait: float, error: str, latency_s: float | None = None) -> None:
    """Report a failed attempt and check the retry wait fits in the run; raises otherwise."""
    context = current()
    if context is None:
        return
    context.retries += 1
    context.emit("retry", error=error, wait_s=wait, latency_s=latency_s)
    context.check(wait)


def before_wait(wait: float) -> None:
    """Report a rate-limit wait and check it fits in the run; raises otherwise."""
    context = current()
    if context is None:
        return
    if wait >= MIN_REPORTED_WAIT_SECONDS:
        context.emit("wait", wait_s=wait)
    context.check(wait)


class ObservedChatModel:
    """Outermost wrapper: checks the stop flag and deadline before each call, reports each
    call's latency and tokens (or its error), and records it on the run's context."""

    def __init__(self, inner: ChatModel, spec: str | None = None) -> None:
        self.inner = inner
        self.spec = spec
        self.provider = inner.provider
        self.model_id = inner.model_id

    def __getattr__(self, name: str) -> Any:  # e.g. settings()
        return getattr(self.inner, name)

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        context = current()
        if context is None:
            return self.inner.complete(system, messages, tools)
        context.check()
        number = context.next_call()
        model = self.spec or f"{self.provider}/{self.model_id}"
        started_at = dt.datetime.now(dt.UTC)
        started = time.monotonic()
        context._start_call(number, model, started_at)
        try:
            response = self.inner.complete(system, messages, tools)
        except Exception as exc:
            from clinicsim.llm.errors import describe_error

            latency = time.monotonic() - started
            error = describe_error(exc)
            # Providers report no usage for a failed call, so it is recorded with no tokens.
            nothing = cost_of(model, TokenUsage())
            context._end_call(
                LLMCall(
                    index=number,
                    role=context.role,
                    model=model,
                    started_at=started_at,
                    latency_s=latency,
                    cost_usd=nothing.cost_usd,
                    cost_basis=nothing.basis,
                    retries=context.retries,
                    error=error,
                )
            )
            context.emit("call", model=model, call=number, latency_s=latency, error=error)
            raise
        latency = time.monotonic() - started
        cost = cost_of(model, response.usage)
        context._end_call(
            LLMCall(
                index=number,
                role=context.role,
                model=model,
                started_at=started_at,
                latency_s=latency,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=cost.cost_usd,
                cost_basis=cost.basis,
                if_billed_usd=cost.if_billed_usd,
                retries=context.retries,
                stop_reason=response.stop_reason,
                text=response.text,
                tool_calls=tuple(
                    {"id": c.id, "name": c.name, "arguments": c.arguments}
                    for c in response.tool_calls
                ),
            )
        )
        context.emit("call", model=model, call=number, latency_s=latency, usage=response.usage)
        return replace(response, call_index=number)
