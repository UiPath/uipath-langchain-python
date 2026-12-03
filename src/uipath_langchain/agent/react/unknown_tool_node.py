"""Answer a tool call whose name is not one of the tools given to the model."""

import logging
from collections.abc import Sequence

from langchain_core.messages import ToolMessage
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from .types import AgentGraphState
from .utils import extract_current_tool_call_index, find_latest_ai_message

logger = logging.getLogger(__name__)


def create_unknown_tool_node(tool_names: Sequence[str]):
    """Create the node that answers a call to an unknown tool with a tool error.

    Args:
        tool_names: Names of the tools given to the model.
    """
    available_tools = ", ".join(tool_names)

    def unknown_tool_node(state: AgentGraphState) -> dict[str, list[ToolMessage]]:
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
        return {
            "messages": [
                ToolMessage(
                    content=(
                        f"Error: {tool_name} is not a valid tool, "
                        f"try one of [{available_tools}]."
                    ),
                    tool_call_id=tool_call["id"],
                    name=tool_name,
                    status="error",
                )
            ]
        }

    return unknown_tool_node
