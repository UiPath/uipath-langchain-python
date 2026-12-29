import re
from collections.abc import Mapping, Sequence

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from uipath.platform.guardrails import BaseGuardrail, GuardrailScope
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.guardrails.types import ExecutionStage

from ...exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from ...react.types import GUARDRAIL_FAILED_ATTEMPT, AgentGuardrailsGraphState
from ..block_detail import block_detail
from .base_action import GuardrailAction, GuardrailActionNode
from .block_action import BlockAction


class FailAndRetryAction(GuardrailAction):
    """Action that fails a blocked tool call and lets the model try again.

    A blocked input goes back to the model as the tool's error, and the last failed
    attempt ends the run like Block. A blocked output ends the run right away: the
    tool already ran, and a retry could repeat what it did.

    Args:
        max_failed_attempts: The failed attempt, per tool and run, that ends the run.
            A successful call starts the count again.
        display_names: What the model is told the tools are called, by tool name.
    """

    def __init__(
        self,
        max_failed_attempts: int,
        display_names: Mapping[str, str] | None = None,
    ) -> None:
        self.max_failed_attempts = max_failed_attempts
        self.display_names = display_names or {}

    @property
    def action_type(self) -> str:
        return "FailAndRetry"

    @property
    def returns_failed_calls(self) -> bool:
        return True

    def action_node(
        self,
        *,
        guardrail: BaseGuardrail,
        scope: GuardrailScope,
        execution_stage: ExecutionStage,
        guarded_component_name: str,
    ) -> GuardrailActionNode:
        raw_node_name = (
            f"{scope.name}_{execution_stage.name}_{guardrail.name}_failandretry"
        )
        node_name = re.sub(r"\W+", "_", raw_node_name.lower()).strip("_")
        tool = self._display_name(guarded_component_name)
        is_input = execution_stage == ExecutionStage.PRE_EXECUTION
        reason = (
            f"{self.max_failed_attempts} failed attempts to call {tool}"
            if is_input
            else f"the output of {tool} was blocked"
        )
        _, end_run = BlockAction(reason).action_node(
            guardrail=guardrail,
            scope=scope,
            execution_stage=execution_stage,
            guarded_component_name=guarded_component_name,
        )

        async def _node(state: AgentGuardrailsGraphState) -> None:
            run_start = state.inner_state.initial_message_count or 0
            attempt = _current_attempt(
                state.messages[run_start:], guarded_component_name
            )
            if not is_input or attempt >= self.max_failed_attempts:
                return await end_run(state)
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.TOOL_CALL_BLOCKED,
                title="Tool call blocked by a guardrail",
                detail=_told_to_model(tool, guardrail, state),
                category=UiPathErrorCategory.USER,
            )

        _node.__metadata__ = {  # type: ignore[attr-defined]
            "guardrail": guardrail,
            "scope": scope,
            "execution_stage": execution_stage,
        }

        return node_name, _node

    def _display_name(self, tool_name: str) -> str:
        name = self.display_names.get(tool_name, tool_name)
        # Some tools have only their sanitized name to show.
        return name.replace("_", " ") if name == tool_name else name


def _told_to_model(
    tool: str, guardrail: BaseGuardrail, state: AgentGuardrailsGraphState
) -> str:
    """Why the call failed, without the validator's reason: it quotes what it found."""
    if state.inner_state.guardrail_validation_error_type is not None:
        return f"{tool} blocked: an input guardrail could not be checked"
    detail = block_detail(guardrail, state.inner_state.guardrail_validation_details)
    blocked = f"{tool} blocked by an input guardrail"
    return f"{blocked}: {detail}" if detail else blocked


def _current_attempt(messages: Sequence[AnyMessage], tool_name: str) -> int:
    """The number of the failed attempt the latest answer of the model makes.

    All calls to the tool in one answer are one attempt. An answer where the tool
    worked, and no call to it was blocked, starts the count again.
    """
    failed_attempts = 0
    blocked = worked = False
    for message in messages:
        if isinstance(message, AIMessage):
            if blocked:
                failed_attempts += 1
            elif worked:
                failed_attempts = 0
            blocked = worked = False
        elif isinstance(message, ToolMessage) and message.name == tool_name:
            if message.response_metadata.get(GUARDRAIL_FAILED_ATTEMPT):
                blocked = True
            elif message.status != "error":
                worked = True
    return failed_attempts + 1
