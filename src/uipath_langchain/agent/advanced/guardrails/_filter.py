"""The ``agent.json`` Filter action, as a middleware action."""

from typing import Any

from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.core.guardrails.guardrails import FieldReference, FieldSource
from uipath.platform.guardrails import GuardrailScope
from uipath.platform.guardrails.decorators import (
    GuardrailAction,
    GuardrailExecutionStage,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.guardrails._action_context import current_action_context


class FilterAction(GuardrailAction):
    """Remove the guardrail's fields from a tool call's arguments or result.

    As on the standard path: before the tool runs, the input fields are removed
    from its arguments; after it runs, the output fields are removed from its
    result. Only top-level fields are removed, and a result that isn't a JSON
    object is left as it is. On any scope other than Tool, a violation ends the
    run with ``TERMINATION_GUARDRAIL_ERROR``.

    The class is named ``FilterAction`` because spans and the enforcement
    contract name an action after its class ("Filter").
    """

    def __init__(self, fields: list[FieldReference] | None = None) -> None:
        """Keep the fields to remove."""
        self.fields = list(fields or [])

    def handle_validation_result(
        self,
        result: GuardrailValidationResult,
        data: str | dict[str, Any],
        guardrail_name: str,
    ) -> str | dict[str, Any] | None:
        """Return ``data`` without the fields for this stage, or ``None``."""
        if result.result != GuardrailValidationResultType.VALIDATION_FAILED:
            return None
        context = current_action_context()
        scope = context.scope if context else None
        if scope != GuardrailScope.TOOL:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR,
                title="Guardrail filter action not supported",
                detail=(
                    "FilterAction is not supported for scope "
                    f"[{scope.name if scope else 'unknown'}] at this time."
                ),
                category=UiPathErrorCategory.SYSTEM,
            )
        source = (
            FieldSource.INPUT
            if context and context.execution_stage == GuardrailExecutionStage.PRE
            else FieldSource.OUTPUT
        )
        removed = {field.path for field in self.fields if field.source == source}
        if not removed or not isinstance(data, dict):
            return None
        kept = {key: value for key, value in data.items() if key not in removed}
        return kept if len(kept) != len(data) else None
