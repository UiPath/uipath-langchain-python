"""Acknowledge control flow calls deferred until regular tools finish."""

from langchain_core.messages import ToolMessage
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from .types import AgentGraphState
from .utils import extract_current_tool_call_index, find_latest_ai_message


def defer_control_tool_node(state: AgentGraphState) -> dict[str, list[ToolMessage]]:
    """Answer the pending control call without executing it."""
    message = find_latest_ai_message(state.messages)
    index = extract_current_tool_call_index(state.messages)
    if (
        message is None
        or index is None
        or (call_id := message.tool_calls[index]["id"]) is None
    ):
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.ROUTING_ERROR,
            title="No pending control tool call to defer.",
            detail="Deferred calls must have an ID so the model can match the response.",
            category=UiPathErrorCategory.SYSTEM,
        )

    return {
        "messages": [
            ToolMessage(
                content="Deferred: other tool calls in this batch must finish first.",
                name=message.tool_calls[index]["name"],
                tool_call_id=call_id,
            )
        ]
    }
