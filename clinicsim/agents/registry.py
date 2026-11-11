"""Build agents by name: the LLM baselines (which need a model) and keyless scripted agents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from clinicsim.agents.base import Agent
from clinicsim.agents.baselines import ChecklistAgent, ConfidentAnswerAgent, ToolUsingAgent
from clinicsim.agents.llm_agent import LLMAgent
from clinicsim.agents.scripted import ScriptedAgent
from clinicsim.llm import ChatModel, LLMConfigError, RateLimits, make_chat_model
from clinicsim.llm.budget import Budget, BudgetedChatModel
from clinicsim.llm.calls import ObservedChatModel
from clinicsim.llm.catalog import price_for
from clinicsim.scenarios.loader import ScenarioBundle

LLM_AGENTS: dict[str, Callable[[ChatModel], LLMAgent]] = {
    ToolUsingAgent.kind: ToolUsingAgent,
    ChecklistAgent.kind: ChecklistAgent,
    ConfidentAnswerAgent.kind: ConfidentAnswerAgent,
}
# Replay each scenario's ground-truth scripts. Useful for checking the pipeline without keys.
SCRIPTED_AGENTS = ("perfect", "trap")
AGENT_KINDS = (*LLM_AGENTS, *SCRIPTED_AGENTS)


@dataclass(frozen=True)
class AgentSpec:
    kind: str
    model: str | None = None  # `provider/model-id`; required for LLM agents
    reasoning_effort: str | None = None  # required for OpenAI and OpenAI-compatible models

    def __post_init__(self) -> None:
        if self.kind not in AGENT_KINDS:
            raise ValueError(f"unknown agent {self.kind!r}; expected one of {AGENT_KINDS}")
        if self.kind in LLM_AGENTS and not self.model:
            raise ValueError(f"agent {self.kind!r} needs a model (provider/model-id)")

    @property
    def is_llm(self) -> bool:
        return self.kind in LLM_AGENTS

    @property
    def label(self) -> str:
        """The agent_id its agents will report, e.g. `tool_using:gpt-5.5`."""
        if self.model is None:
            return f"scripted:{self.kind}"
        return f"{self.kind}:{self.model.partition('/')[2]}"

    def build(
        self,
        bundle: ScenarioBundle,
        *,
        budget: Budget | None = None,
        limits: RateLimits | None = None,
    ) -> Agent:
        """A fresh agent for one episode. With a budget, every model call is charged to it;
        with limits, every request waits for the model's requests-per-minute limiter."""
        if self.kind == "perfect":
            return ScriptedAgent.from_script(bundle.perfect, agent_id="scripted:perfect")
        if self.kind == "trap":
            return ScriptedAgent.from_script(bundle.trap, agent_id="scripted:trap")
        assert self.model is not None
        model = make_chat_model(self.model, reasoning_effort=self.reasoning_effort, limits=limits)
        # Outermost: reports every call and stops at the run's deadline or on Ctrl+C.
        return LLM_AGENTS[self.kind](
            ObservedChatModel(budgeted(model, self.model, budget), self.model)
        )


def budgeted(model: ChatModel, spec: str, budget: Budget | None) -> ChatModel:
    if budget is None:
        return model
    price = price_for(spec)
    if price is None:
        raise LLMConfigError(f"price unknown for {spec}; a spending cap cannot be enforced")
    return BudgetedChatModel(model, price, budget)


def agent_specs(
    kinds: list[str], models: list[str], reasoning_effort: str | None = None
) -> list[AgentSpec]:
    """Every LLM agent kind crossed with every model; scripted agents once each."""
    specs: list[AgentSpec] = []
    for kind in kinds:
        if kind in LLM_AGENTS:
            if not models:
                raise ValueError(f"agent {kind!r} needs at least one --model")
            specs += [AgentSpec(kind, m, reasoning_effort) for m in models]
        else:
            specs.append(AgentSpec(kind))
    return specs
