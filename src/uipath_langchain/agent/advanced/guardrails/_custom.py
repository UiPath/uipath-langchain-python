"""The middleware for one ``agent.json`` custom guardrail: rules evaluated locally."""

from collections.abc import Mapping, Sequence

from uipath.core.guardrails import DeterministicGuardrail
from uipath.platform.guardrails import GuardrailScope
from uipath.platform.guardrails.decorators import GuardrailAction

from uipath_langchain.agent.tools.internal_tools.create_file_tool import (
    CreateFileTool,
)

from ._middleware import AgentJsonGuardrailMiddleware


class AgentJsonCustomGuardrailMiddleware(AgentJsonGuardrailMiddleware):
    """One ``agent.json`` custom guardrail, at Tool scope.

    The shared middleware evaluates the rules and gives output rules the
    arguments the tool received.

    Args:
        guardrail: The custom guardrail, converted from ``agent.json``.
        action: The middleware action its ``agent.json`` action maps to.
        scopes: The scopes to hook; Tool only.
        hook_name: Prefix of the hook names, unique within one agent.
        tool_names: The tools Tool scope checks; the selector's names if omitted.
        create_files: The agent's Create File tools that read ``filePath`` from
            a workspace, by name: a check of such a call reads the file's text.
    """

    _guardrail: DeterministicGuardrail

    def __init__(
        self,
        guardrail: DeterministicGuardrail,
        action: GuardrailAction,
        scopes: Sequence[GuardrailScope],
        hook_name: str,
        tool_names: Sequence[str] | None = None,
        *,
        create_files: Mapping[str, CreateFileTool] | None = None,
    ) -> None:
        """Build the Tool scope hook."""
        super().__init__(
            guardrail, action, scopes, hook_name, tool_names, create_files=create_files
        )
