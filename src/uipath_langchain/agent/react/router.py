"""Routing functions for conditional edges in the agent graph."""

from collections.abc import Container, Mapping
from typing import Literal

from langchain_core.messages import AIMessage
from uipath.agent.react import END_EXECUTION_TOOL
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from .types import FLOW_CONTROL_TOOLS, AgentGraphNode, AgentGraphState
from .utils import (
    extract_current_tool_call_index,
    find_latest_ai_message,
)

# Set by LLM Gateway (and forwarded by AgentHub) when the call ran on the
# tenant's own model deployment. The UiPath chat models copy it into the
# message's ``response_metadata["headers"]``.
_BYO_EXECUTION_HEADER = "x-uipath-llmgateway-isbyoexecution"


def _is_byo_execution(message: AIMessage) -> bool:
    """Whether the tenant's own (BYO) model deployment produced this message."""
    headers = message.response_metadata.get("headers")
    if not isinstance(headers, Mapping):
        return False
    for name, value in headers.items():
        if str(name).lower() == _BYO_EXECUTION_HEADER:
            return str(value).strip().lower() == "true"
    return False


def create_route_agent(
    valid_targets: Container[str] | None = None,
    verify_output_files: bool = False,
    tool_names: Container[str] | None = None,
):
    """Create the conditional-edge routing function.

    Args:
        valid_targets: Allowed routing destinations
        verify_output_files: Send ``end_execution`` through the output-file
            verification node instead of straight to TERMINATE.
        tool_names: Names of the tools given to the model. A call to another
            name routes to UNKNOWN_TOOL, which answers it with a tool error.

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

            # An empty answer from the tenant's own model is the deployment's
            # behaviour, not a platform fault; from a managed model it is ours.
            raise AgentRuntimeError(
                code=AgentRuntimeErrorCode.ROUTING_ERROR,
                title="Agent produced empty response without tool calls.",
                detail="The model returned no content and no tool calls. "
                "If you are using a BYOM configuration, verify your model deployment.",
                category=(
                    UiPathErrorCategory.DEPLOYMENT
                    if _is_byo_execution(last_message)
                    else UiPathErrorCategory.SYSTEM
                ),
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
            if verify_output_files and current_tool_name == END_EXECUTION_TOOL.name:
                return AgentGraphNode.VERIFY_OUTPUT_FILES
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
