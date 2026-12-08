"""Run ``agent.json`` guardrails on an advanced agent as middleware.

Agent scope runs on the main agent only; subagents get LLM and Tool scope.

Known gaps in the shared middleware: LLM input checks read the whole
conversation, output checks skip tool-call arguments, and a reviewer's edit to
an LLM input after the first model call is not applied.

Tools and subagents called from the code interpreter's ``eval`` run without
guardrails.
"""

from ._builder import AdvancedAgentGuardrails, build_advanced_agent_guardrails

__all__ = [
    "AdvancedAgentGuardrails",
    "build_advanced_agent_guardrails",
]
