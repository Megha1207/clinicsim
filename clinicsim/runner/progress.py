"""One line per model call, retry and rate-limit wait, so a long experiment shows it is alive."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from clinicsim.llm.calls import CallEvent


def format_event(event: CallEvent, *, now: Callable[[], float] = time.time) -> str:
    stamp = time.strftime("%H:%M:%S", time.localtime(now()))
    head = f"{stamp} [{event.run}]"
    if event.kind == "start":
        return f"{head} started"
    where = f"{head} call {event.call} {event.model or ''}".rstrip()
    latency = f"{event.latency_s:.1f}s" if event.latency_s is not None else "?"
    if event.kind == "wait":
        return f"{where}: waiting {event.wait_s:.0f}s for the --rpm limit"
    if event.kind == "retry":
        return (
            f"{where}: attempt failed after {latency}: {event.error}; "
            f"retrying in {event.wait_s:.0f}s"
        )
    if event.error is not None:
        return f"{where}: FAILED after {latency}: {event.error}"
    usage = event.usage
    tokens = f"{usage.input_tokens:,} in / {usage.output_tokens:,} out tokens" if usage else ""
    return f"{where}: {latency}, {tokens}".rstrip(", ")


class ProgressPrinter:
    """Thread-safe event sink: worker threads print whole lines, never interleaved."""

    def __init__(
        self,
        echo: Callable[[str], None],
        *,
        quiet: bool = False,
        kinds: frozenset[str] | None = None,
    ) -> None:
        self._echo = echo
        self.quiet = quiet
        self.kinds = kinds  # None: every kind
        self._lock = threading.Lock()

    def __call__(self, event: CallEvent) -> None:
        if self.quiet:  # --quiet: only the one line per finished run, printed elsewhere
            return
        if self.kinds is not None and event.kind not in self.kinds:
            return
        line = format_event(event)
        with self._lock:
            self._echo(line)
