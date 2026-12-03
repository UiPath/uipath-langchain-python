"""Run ``agent.json`` guardrails on an advanced agent as middleware.

Agent scope runs on the main agent only; subagents get LLM and Tool scope.

Known gaps in the shared middleware: LLM input checks read the whole
conversation, output checks skip tool-call arguments, Escalate re-evaluates on
resume and doesn't apply reviewer edits, and errors are logged, not raised.

Tools and subagents called from the code interpreter's ``eval`` run without
guardrails.
"""

from ._builder import AdvancedAgentGuardrails, build_advanced_agent_guardrails
from ._deterministic import AgentJsonDeterministicGuardrailMiddleware
from ._escalate import AgentJsonEscalateAction
from ._middleware import AgentJsonGuardrailMiddleware

__all__ = [
    "AdvancedAgentGuardrails",
    "AgentJsonDeterministicGuardrailMiddleware",
    "AgentJsonEscalateAction",
    "AgentJsonGuardrailMiddleware",
    "build_advanced_agent_guardrails",
]
