"""Agents: the interface, LLM adapters, and the ScriptedAgent used by tests."""

from clinicsim.agents.base import Agent, AgentStep, TaskBrief
from clinicsim.agents.baselines import ChecklistAgent, ConfidentAnswerAgent, ToolUsingAgent
from clinicsim.agents.llm_agent import LLMAgent
from clinicsim.agents.registry import AGENT_KINDS, AgentSpec, agent_specs
from clinicsim.agents.scripted import ScriptedAgent

__all__ = [
    "AGENT_KINDS",
    "Agent",
    "AgentSpec",
    "AgentStep",
    "ChecklistAgent",
    "ConfidentAnswerAgent",
    "LLMAgent",
    "ScriptedAgent",
    "TaskBrief",
    "ToolUsingAgent",
    "agent_specs",
]
