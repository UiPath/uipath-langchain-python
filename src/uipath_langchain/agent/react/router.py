"""Routing functions for conditional edges in the agent graph."""

from collections.abc import Container
from typing import Literal

from uipath.agent.react import END_EXECUTION_TOOL
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from .types import FLOW_CONTROL_TOOLS, AgentGraphNode, AgentGraphState
from .utils import (
    extract_current_tool_call_index,
    find_latest_ai_message,
)


def create_route_agent(
    valid_targets: Container[str] | None = None,
    verify_output_files: bool = False,
    tool_names: Container[str] | None = None,
    validate_output: bool = False,
):
    """Create the conditional-edge routing function.

    Args:
        valid_targets: Allowed routing destinations
        verify_output_files: Send ``end_execution`` through the output-file
            verification node instead of straight to TERMINATE.
        tool_names: Names of the tools given to the model. A call to another
            name routes to UNKNOWN_TOOL, which answers it with a tool error.
        validate_output: Send ``end_execution`` through the output validation
            node instead of straight to TERMINATE. Output-file verification,
            when enabled, still runs first and hands on to validation.

    Returns:
        Routing function for LangGraph conditional edges
    """

    def route_agent(
        state: AgentGraphState,
    ) -> str | Literal[AgentGraphNode.AGENT, AgentGraphNode.TERMINATE]:
        """Route after agent: handles sequential tool execution.

        Routing logic:
        1. Get current tool call index from messages
        2. If current tool call index is None (all tools completed), route to AGENT
        3. If current tool call is a flow control tool, route to TERMINATE
        4. If the tool was not given to the model, route to UNKNOWN_TOOL
        5. Otherwise, route to the specific tool node

        A tool-less turn with content always loops back to AGENT: the router can't
        tell whether tool_choice was actually forced on the wire (handlers silently
        downgrade it under thinking), so the LLM node owns stall accounting —
        forcing, the extraction retry, and the deterministic failure.

        Returns:
            - str: Single tool node name for sequential execution
            - AgentGraphNode.AGENT: When all tool calls completed or no tool calls
            - AgentGraphNode.TERMINATE: For control flow termination

        Raises:
            AgentNodeRoutingException: When encountering unexpected state
        """
        messages = state.messages
        last_message = find_latest_ai_message(messages)
        if last_message is None:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.ROUTING_ERROR,
                title="No AIMessage found in messages.",
                detail="The agent state contains no AIMessage, which is required for routing decisions.",
                category=UiPathErrorCategory.SYSTEM,
            )

        if not last_message.tool_calls:
            if last_message.content:
                return AgentGraphNode.AGENT

            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.ROUTING_ERROR,
                title="Agent produced empty response without tool calls.",
                detail="The model returned no content and no tool calls. "
                "If you are using a BYOM configuration, verify your model deployment.",
                category=UiPathErrorCategory.SYSTEM,
            )

        current_index = extract_current_tool_call_index(messages)

        # all tool calls completed, go back to agent
        if current_index is None:
            return AgentGraphNode.AGENT

        current_tool_call = last_message.tool_calls[current_index]
        current_tool_name = current_tool_call["name"]

        if current_tool_name in FLOW_CONTROL_TOOLS and (
            tool_names is None or current_tool_name in tool_names
        ):
            if current_tool_name == END_EXECUTION_TOOL.name:
                if verify_output_files:
                    return AgentGraphNode.VERIFY_OUTPUT_FILES
                if validate_output:
                    return AgentGraphNode.VALIDATE_OUTPUT
            return AgentGraphNode.TERMINATE

        if tool_names is not None and current_tool_name not in tool_names:
            return AgentGraphNode.UNKNOWN_TOOL

        if valid_targets is not None and current_tool_name not in valid_targets:
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.ROUTING_ERROR,
                title="Agent routed to an unknown destination",
                detail=(
                    f"The agent attempted to route to '{current_tool_name}', "
                    "which is not a registered tool or control node."
                ),
                category=UiPathErrorCategory.SYSTEM,
            )

        return current_tool_name

    return route_agent
