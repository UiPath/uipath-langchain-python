"""Run ``agent.json`` guardrails on an advanced agent as middleware.

Agent scope runs on the main agent only; subagents get LLM and Tool scope.

Known gaps in the shared middleware: LLM input checks read the whole
conversation, output checks skip tool-call arguments, and a reviewer's edit to
an LLM input after the first model call is not applied.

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
