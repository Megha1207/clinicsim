"""A spending cap shared by every model call in an experiment, across worker threads."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from clinicsim.llm.base import ChatModel, LLMResponse, Message
from clinicsim.llm.catalog import Price


class BudgetExceeded(RuntimeError):
    """Spend reached the cap. The run in progress is recorded as incomplete."""


class Budget:
    def __init__(self, max_usd: float) -> None:
        self.max_usd = max_usd
        self._spent = 0.0
        self._lock = threading.Lock()

    @property
    def spent(self) -> float:
        with self._lock:
            return self._spent

    @property
    def exceeded(self) -> bool:
        """Spend reached the cap. A $0 cap (e.g. free-tier models only) holds until any spend."""
        spent = self.spent
        return spent >= self.max_usd and spent > 0

    def charge(self, usd: float) -> None:
        with self._lock:
            self._spent += usd

    def check(self) -> None:
        if self.exceeded:
            raise BudgetExceeded(f"spent ${self.spent:.2f} of the ${self.max_usd:.2f} cap")


class BudgetedChatModel:
    """Checks the budget before each call and charges it after.

    The cap can be overshot by at most the calls already in flight, one per worker.
    """

    def __init__(self, inner: ChatModel, price: Price, budget: Budget) -> None:
        self.inner = inner
        self.price = price
        self.budget = budget
        self.provider = inner.provider
        self.model_id = inner.model_id

    def __getattr__(self, name: str) -> Any:  # e.g. settings()
        return getattr(self.inner, name)

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        self.budget.check()
        response = self.inner.complete(system, messages, tools)
        self.budget.charge(self.price.cost(response.usage))
        return response
