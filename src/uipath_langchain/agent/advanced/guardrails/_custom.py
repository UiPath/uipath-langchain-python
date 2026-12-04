"""The middleware for one ``agent.json`` custom guardrail: rules evaluated locally."""

from contextvars import ContextVar
from typing import Any

from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from uipath.core.guardrails import (
    DeterministicGuardrail,
    DeterministicGuardrailsService,
    GuardrailValidationResult,
)
from uipath.platform.guardrails import DetectionScope, GuardrailScope
from uipath.platform.guardrails.decorators import GuardrailExecutionStage

from uipath_langchain.guardrails.middlewares._enforcement import EnforcementContext
from uipath_langchain.guardrails.middlewares._spans import (
    guardrail_evaluation_span,
    set_validation_result,
)

from ._middleware import AgentJsonGuardrailMiddleware

# Tool call arguments, for output rules.
_tool_call_args: ContextVar[dict[str, Any] | None] = ContextVar(
    "uipath_guardrail_tool_call_args", default=None
)


class AgentJsonCustomGuardrailMiddleware(AgentJsonGuardrailMiddleware):
    """One ``agent.json`` custom guardrail: Tool scope, rules evaluated locally."""

    _guardrail: DeterministicGuardrail  # type: ignore[assignment]
    detection_scope = DetectionScope.TEXT

    def _enforcement(
        self,
        scope: GuardrailScope | None,
        stage: GuardrailExecutionStage | None,
    ) -> EnforcementContext:
        return EnforcementContext(
            scope=scope,
            stage=stage,
            action=self.action,
            guardrail_name=self._name,
            guardrail_type="custom",
        )

    def _evaluate_guardrail(
        self,
        input_data: str | dict[str, Any],
        attachments: Any = None,
        *,
        enforcement: EnforcementContext | None = None,
    ) -> GuardrailValidationResult:
        service = DeterministicGuardrailsService()
        data = input_data if isinstance(input_data, dict) else {"input": input_data}
        with guardrail_evaluation_span(self._name, self._guardrail.description) as span:
            if (
                enforcement is not None
                and enforcement.stage == GuardrailExecutionStage.POST
            ):
                result = service.evaluate_post_deterministic_guardrail(
                    input_data=_tool_call_args.get() or {},
                    output_data=data,
                    guardrail=self._guardrail,
                )
            else:
                result = service.evaluate_pre_deterministic_guardrail(
                    input_data=data, guardrail=self._guardrail
                )
            set_validation_result(span, result, enforcement)
        return result

    async def _run_tool_guardrail(
        self, request: ToolCallRequest, handler: Any
    ) -> ToolMessage | Command[Any]:
        token = _tool_call_args.set(_call_args(request))

        async def run_tool(forwarded: ToolCallRequest) -> ToolMessage | Command[Any]:
            _tool_call_args.set(_call_args(forwarded))
            return await handler(forwarded)

        try:
            return await super()._run_tool_guardrail(request, run_tool)
        finally:
            _tool_call_args.reset(token)


def _call_args(request: ToolCallRequest) -> dict[str, Any] | None:
    args = request.tool_call.get("args")
    return args if isinstance(args, dict) else None
