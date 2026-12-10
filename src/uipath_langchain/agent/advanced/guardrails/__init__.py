"""Run ``agent.json`` guardrails on an advanced agent as middleware.

Agent scope runs on the main agent only; subagents get LLM and Tool scope.

A tool with an Escalate guardrail is kept out of the code interpreter; one with
other Tool-scope guardrails goes in as a guarded copy (see ``_sandbox``). A
Block inside ``eval``, from a copy or from a subagent started with ``task()``,
ends the run, and no tool starts after it in that ``eval``.
"""

from ._builder import AdvancedAgentGuardrails, build_advanced_agent_guardrails

__all__ = [
    "AdvancedAgentGuardrails",
    "build_advanced_agent_guardrails",
]
