import re
from typing import Any

from uipath.platform.guardrails import (
    BaseGuardrail,
    GuardrailScope,
    GuardrailTerminationMode,
)

from uipath_langchain.agent.guardrails.types import ExecutionStage

from ...exceptions import AgentRuntimeError
from ...react.types import AgentGuardrailsGraphState
from ...react.utils import extract_current_tool_call_index, find_latest_ai_message
from .base_action import GuardrailAction, GuardrailActionNode
from .block_action import BlockAction


class UserConfirmationAction(GuardrailAction):
    """Action that has the chat's user confirm a tool call whose input was blocked.

    The node only requests it: the user is asked once the other input checks ran, so
    a block among them wins. It acts like Block when the check could not be done,
    outside a guarded chat, where nobody can be asked, on an output, and on an input
    the user was already asked about.
    """

    asks_user = True

    @property
    def action_type(self) -> str:
        return "UserConfirmation"

    @property
    def termination_mode(self) -> GuardrailTerminationMode:
        """One violation is enough to ask, so scanning stops at the first."""
        return GuardrailTerminationMode.FAIL_FAST

    def action_node(
        self,
        *,
        guardrail: BaseGuardrail,
        scope: GuardrailScope,
        execution_stage: ExecutionStage,
        guarded_component_name: str,
    ) -> GuardrailActionNode:
        raw_node_name = (
            f"{scope.name}_{execution_stage.name}_{guardrail.name}_userconfirmation"
        )
        node_name = re.sub(r"\W+", "_", raw_node_name.lower()).strip("_")
        is_input = execution_stage == ExecutionStage.PRE_EXECUTION
        can_ask = self.guards_chat and self.asks_user

        async def _node(state: AgentGuardrailsGraphState) -> dict[str, Any]:
            call_id = _current_call_id(state, guarded_component_name)
            answer = state.inner_state.tool_confirmation
            if state.inner_state.guardrail_validation_error_type is not None:
                reason = f"{guarded_component_name} could not be checked"
            elif not is_input:
                reason = f"the output of {guarded_component_name} was blocked"
            elif (
                not can_ask
                or call_id is None
                or _runs_on_local_robot(guarded_component_name)
            ):
                reason = f"the user can't be asked about {guarded_component_name} here"
            elif answer is not None and answer.tool_call_id == call_id:
                reason = f"the input the user edited for {guarded_component_name} was blocked"
            else:
                return {"inner_state": {"confirmation_requested": call_id}}
            _, block = BlockAction(reason).action_node(
                guardrail=guardrail,
                scope=scope,
                execution_stage=execution_stage,
                guarded_component_name=guarded_component_name,
            )
            return await block(state)

        _node.__metadata__ = {  # type: ignore[attr-defined]
            "guardrail": guardrail,
            "scope": scope,
            "execution_stage": execution_stage,
        }

        return node_name, _node


def _runs_on_local_robot(tool_name: str) -> bool:
    """Whether the chat runs the tool's calls, as in ``GuardrailAction.without_asking``."""
    from uipath_langchain.agent.tools.local_robot import exchange_local_robot_processes

    return tool_name in (exchange_local_robot_processes.get() or {})


def _current_call_id(state: AgentGuardrailsGraphState, tool_name: str) -> str | None:
    message = find_latest_ai_message(state.messages)
    try:
        index = extract_current_tool_call_index(state.messages, tool_name)
    except AgentRuntimeError:
        return None
    if message is None or index is None:
        return None
    return message.tool_calls[index]["id"]
