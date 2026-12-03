"""Answer a tool call whose name is not one of the tools given to the model."""

import logging
import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, ToolMessage
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from ..messages.message_utils import replace_tool_calls
from .types import AgentGraphState
from .utils import extract_current_tool_call_index, find_latest_ai_message

logger = logging.getLogger(__name__)

_INVALID_TOOL_NAME_CHARS = re.compile(r"[^a-zA-Z0-9_-]")
_MAX_TOOL_NAME_LENGTH = 64


def _replayable_tool_name(name: str) -> str:
    """``name`` in the form that Bedrock and Anthropic accept in a replayed call."""
    return _INVALID_TOOL_NAME_CHARS.sub("_", name)[:_MAX_TOOL_NAME_LENGTH] or "_"


def create_unknown_tool_node(tool_names: Sequence[str]):
    """Create the node that answers a call to an unknown tool with a tool error.

    Args:
        tool_names: Names of the tools given to the model.
    """
    available_tools = ", ".join(tool_names)

    def unknown_tool_node(
        state: AgentGraphState,
    ) -> dict[str, list[AIMessage | ToolMessage]]:
        last_message = find_latest_ai_message(state.messages)
        index = extract_current_tool_call_index(state.messages)
        if last_message is None or index is None:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.ROUTING_ERROR,
                title="Unknown tool node reached without a pending tool call.",
                detail="The router sends only a pending call to an unknown tool to this node.",
                category=UiPathErrorCategory.SYSTEM,
            )

        tool_call = last_message.tool_calls[index]
        tool_name = tool_call["name"]
        logger.warning("The model called '%s', which is not a tool", tool_name)

        messages: list[AIMessage | ToolMessage] = []
        replayable_name = _replayable_tool_name(tool_name)
        if replayable_name != tool_name:
            tool_calls = list(last_message.tool_calls)
            tool_calls[index] = {**tool_call, "name": replayable_name}
            messages.append(replace_tool_calls(last_message, tool_calls))

        messages.append(
            ToolMessage(
                content=(
                    f"Error: {tool_name} is not a valid tool, "
                    f"try one of [{available_tools}]."
                ),
                tool_call_id=tool_call["id"],
                name=replayable_name,
                status="error",
            )
        )
        return {"messages": messages}

    return unknown_tool_node
