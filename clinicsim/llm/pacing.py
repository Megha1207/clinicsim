"""Request pacing: a requests-per-minute limit shared across worker threads, and parsing of
the server's retry-after hint on 429 responses."""

from __future__ import annotations

import email.utils
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

from clinicsim.llm import calls as llm_calls
from clinicsim.llm.base import ChatModel, LLMResponse, Message

WINDOW_SECONDS = 60.0


class RateLimiter:
    """At most `rpm` requests in any 60-second window. Thread-safe; `acquire` blocks."""

    def __init__(
        self,
        rpm: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rpm < 1:
            raise ValueError("rpm must be at least 1")
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Wait until a request may be sent, record it, and return the seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._sent and now - self._sent[0] >= WINDOW_SECONDS:
                    self._sent.popleft()
                if len(self._sent) < self.rpm:
                    self._sent.append(now)
                    return waited
                delay = WINDOW_SECONDS - (now - self._sent[0])
            # Reported as progress; raises if the wait would pass the run's deadline.
            llm_calls.before_wait(delay)
            self._sleep(delay)
            waited += delay


class RateLimits:
    """One limiter per model spec (`provider/model-id`), since providers limit per model."""

    def __init__(self, rpm: int, **limiter_kwargs: Any) -> None:
        self.rpm = rpm
        self._kwargs = limiter_kwargs
        self._limiters: dict[str, RateLimiter] = {}
        self._lock = threading.Lock()

    def for_model(self, spec: str) -> RateLimiter:
        with self._lock:
            if spec not in self._limiters:
                self._limiters[spec] = RateLimiter(self.rpm, **self._kwargs)
            return self._limiters[spec]


class RateLimitedChatModel:
    """Waits for the limiter before each call. Used for adapters that do not pace themselves
    (the OpenAI and Anthropic SDKs retry internally, and those retries are not counted)."""

    def __init__(self, inner: ChatModel, limiter: RateLimiter) -> None:
        self.inner = inner
        self.limiter = limiter
        self.provider = inner.provider
        self.model_id = inner.model_id

    def __getattr__(self, name: str) -> Any:  # e.g. settings()
        return getattr(self.inner, name)

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        self.limiter.acquire()
        return self.inner.complete(system, messages, tools)


_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)s\s*$")


def retry_after_seconds(exc: Any, *, now: Callable[[], float] = time.time) -> float | None:
    """The wait a 429 response asks for, or None if it gives none.

    Read in order: the `retry-after-ms` header, the `retry-after` header (seconds or an HTTP
    date), then a `google.rpc.RetryInfo` `retryDelay` (e.g. "37s") in the error body.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    for name, divisor in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            return max(0.0, float(value) / divisor)
        except ValueError:
            if name == "retry-after":
                parsed = email.utils.parsedate_tz(value)
                if parsed is not None:
                    return max(0.0, float(email.utils.mktime_tz(parsed)) - now())
    return _retry_info_delay(getattr(exc, "body", None))


def _retry_info_delay(body: Any) -> float | None:
    """`retryDelay` from google.rpc.RetryInfo details; the body may be a list or wrapped."""
    if isinstance(body, list):
        body = body[0] if body else None
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    details = body.get("details") if isinstance(body, dict) else None
    for detail in details if isinstance(details, list) else []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("RetryInfo"):
            match = _DURATION.match(str(detail.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return None
