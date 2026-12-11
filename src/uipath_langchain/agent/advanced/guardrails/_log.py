"""The ``agent.json`` Log action, as a middleware action."""

import logging
from dataclasses import dataclass
from typing import Any

from uipath.core.guardrails import (
    GuardrailValidationResult,
    GuardrailValidationResultType,
)
from uipath.platform.guardrails.decorators import GuardrailExecutionStage, LogAction

from uipath_langchain.guardrails._action_context import current_action_context
from uipath_langchain.guardrails.middlewares._spans import ConfiguredReason

logger = logging.getLogger(__name__)

_STAGE_NAMES = {
    GuardrailExecutionStage.PRE: "PRE_EXECUTION",
    GuardrailExecutionStage.POST: "POST_EXECUTION",
}


@dataclass
class AgentJsonLogAction(LogAction, ConfiguredReason):
    """Log a violation with the message, or one naming the scope and stage."""

    def handle_validation_result(
        self,
        result: GuardrailValidationResult,
        data: str | dict[str, Any],
        guardrail_name: str,
    ) -> str | dict[str, Any] | None:
        """Log the violation and return ``None``."""
        if result.result != GuardrailValidationResultType.VALIDATION_FAILED:
            return None
        context = current_action_context()
        scope = context.scope.name if context and context.scope else None
        stage = (
            _STAGE_NAMES.get(context.execution_stage)
            if context and context.execution_stage
            else None
        )
        message = (
            self.message
            or f"Guardrail [{guardrail_name}] validation failed for [{scope}] [{stage}] with the following reason: {result.reason}"
        )
        logger.log(self.severity_level, message)
        return None


AgentJsonLogAction.__name__ = LogAction.__name__
AgentJsonLogAction.__qualname__ = LogAction.__qualname__
