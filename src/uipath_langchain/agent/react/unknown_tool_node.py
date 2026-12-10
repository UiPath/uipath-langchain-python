"""Answer a tool call whose name is not one of the tools given to the model."""

import logging
from collections.abc import Collection
from typing import cast

from langchain_core.messages import AIMessage, ToolMessage
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from ..messages.message_utils import replace_tool_calls
from ..tools.utils import to_replayable_tool_name, unknown_tool_message
from .types import AgentGraphState
from .utils import extract_current_tool_call_index, find_latest_ai_message

logger = logging.getLogger(__name__)


def unknown_tool_node(
    state: AgentGraphState,
    tool_names: Collection[str] = frozenset(),
) -> dict[str, list[AIMessage | ToolMessage]]:
    """Answer the pending call to an unknown tool with a tool error.

    Args:
        state: The agent graph state with the pending call to an unknown tool.
        tool_names: The names of the tools given to the model; the replayed name
            never takes one of them.

    Returns:
        The messages update: the AIMessage with the call renamed to a
        provider-valid name, when it changed, and the tool error answering it.

    Raises:
        AgentRuntimeError: ROUTING_ERROR when there is no pending tool call.
    """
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
    replayable_name = to_replayable_tool_name(tool_name, tool_names)
    if replayable_name != tool_name:
        tool_calls = list(last_message.tool_calls)
        tool_calls[index] = {**tool_call, "name": replayable_name}
        messages.append(replace_tool_calls(last_message, tool_calls))

    messages.append(unknown_tool_message(replayable_name, cast(str, tool_call["id"])))
    return {"messages": messages}
