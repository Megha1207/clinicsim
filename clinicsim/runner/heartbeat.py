"""A background heartbeat for a running experiment, so a crashed process can be detected.

It runs on its own thread with its own database session: the main thread can be busy for
minutes (storing a run, or waiting on the judge) without the experiment looking dead.
"""

from __future__ import annotations

import threading
from types import TracebackType

from sqlalchemy import Engine
from sqlmodel import Session

from clinicsim.storage import touch_experiment

HEARTBEAT_SECONDS = 30.0


class Heartbeat:
    def __init__(
        self, engine: Engine, experiment_id: int, interval_s: float = HEARTBEAT_SECONDS
    ) -> None:
        self.engine = engine
        self.experiment_id = experiment_id
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"heartbeat-{experiment_id}", daemon=True
        )

    def __enter__(self) -> Heartbeat:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                with Session(self.engine) as session:
                    touch_experiment(session, self.experiment_id)
            except Exception:  # a missed beat is harmless; the next one retries
                continue
