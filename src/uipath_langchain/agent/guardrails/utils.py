import json
import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from uipath.core.guardrails import GuardrailSelector
from uipath.platform.guardrails import GuardrailScope

from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.guardrails.types import ExecutionStage
from uipath_langchain.agent.messages.guardrail_payloads import (
    Payload,
    answer_payload,
    input_payload,
    tool_call_args,
)
from uipath_langchain.agent.react.types import AgentGuardrailsGraphState
from uipath_langchain.agent.react.utils import (
    extract_current_tool_call_index,
    find_latest_ai_message,
)
from uipath_langchain.agent.tools.utils import sanitize_tool_name

logger = logging.getLogger(__name__)


def _extract_tool_args_from_message(
    message: AnyMessage, tool_name: str
) -> dict[str, Any]:
    """Extract tool call arguments from an AIMessage.

    Args:
        message: The message to extract from.
        tool_name: Name of the tool to extract arguments from.

    Returns:
        Dict containing tool call arguments, or empty dict if not found.
    """
    if not isinstance(message, AIMessage):
        return {}

    if not message.tool_calls:
        return {}

    # Find the first tool call with matching name
    for tool_call in message.tool_calls:
        call_name = (
            tool_call.get("name")
            if isinstance(tool_call, dict)
            else getattr(tool_call, "name", None)
        )
        if call_name == tool_name:
            # Extract args from the tool call
            args = (
                tool_call.get("args")
                if isinstance(tool_call, dict)
                else getattr(tool_call, "args", None)
            )
            if args is not None:
                # Args should already be a dict
                if isinstance(args, dict):
                    return args
                # If it's a JSON string, parse it
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        logger.warning(
                            "Failed to parse tool args as JSON for tool '%s'", tool_name
                        )
                        return {}

    return {}


def _tool_call_field(tool_call: Any, field: str) -> Any:
    """Read ``field`` from a tool call given as a dict or an object."""
    if isinstance(tool_call, dict):
        return tool_call.get(field)
    return getattr(tool_call, field, None)


def current_tool_call_args(
    messages: list[AnyMessage],
    tool_name: str,
    execution_stage: ExecutionStage,
) -> dict[str, Any]:
    """Arguments of the ``tool_name`` call a tool guardrail is about.

    One AI message can carry several tool calls, executed one after another with a
    ToolMessage appended after each. The call under evaluation is therefore not "the
    first call named ``tool_name``" but, before execution, the first one without a
    ToolMessage yet (the same selection the tool node makes), and after execution,
    the ``tool_name`` call the last ToolMessage answers. Falls back to the first
    matching call when the history has no such ToolMessage bookkeeping.
    """
    if not messages:
        return {}

    ai_message = find_latest_ai_message(messages)
    if ai_message is None or not ai_message.tool_calls:
        return {}

    selected: Any = None
    if execution_stage == ExecutionStage.PRE_EXECUTION:
        try:
            index = extract_current_tool_call_index(messages, tool_name)
        except AgentRuntimeError:
            index = None
        if index is not None and index < len(ai_message.tool_calls):
            selected = ai_message.tool_calls[index]
    else:
        last_message = messages[-1]
        if isinstance(last_message, ToolMessage):
            selected = next(
                (
                    call
                    for call in ai_message.tool_calls
                    if _tool_call_field(call, "id") == last_message.tool_call_id
                    and _tool_call_field(call, "name") == tool_name
                ),
                None,
            )

    if selected is None:
        return _extract_tool_args_from_message(ai_message, tool_name)

    return _extract_tool_args_from_message(
        AIMessage(content="", tool_calls=[selected]), tool_name
    )


_extract_tools_args_from_message = tool_call_args


def llm_payload(messages: list[AnyMessage], execution_stage: ExecutionStage) -> Payload:
    """What an LLM check reads: the new input before the call, the answer after it."""
    if execution_stage == ExecutionStage.PRE_EXECUTION:
        return input_payload(messages)
    answer = find_latest_ai_message(messages)
    return answer_payload(answer) if answer else ""


def _extract_tool_output_data(state: AgentGuardrailsGraphState) -> dict[str, Any]:
    """Extract tool execution output as dict for POST_EXECUTION deterministic guardrails.

    Args:
        state: The current agent graph state.

    Returns:
        Dict containing tool output. If output is not valid JSON, wraps it in {"output": content}.
    """
    if not state.messages:
        return {}

    last_message = state.messages[-1]
    if not isinstance(last_message, ToolMessage):
        return {}

    content = last_message.content
    if not content:
        return {}

    # Try to parse as JSON first
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                return parsed
            else:
                # JSON array or primitive - wrap it
                return {"output": parsed}
        except json.JSONDecodeError:
            # Try to parse as Python literal (dict/list representation)
            try:
                import ast

                parsed = ast.literal_eval(content)
                if isinstance(parsed, dict):
                    return parsed
                else:
                    return {"output": parsed}
            except (ValueError, SyntaxError):
                logger.warning("Tool output is not valid JSON or Python literal")
                return {"output": content}
    elif isinstance(content, dict):
        return content
    else:
        # List or other type
        return {"output": content}


def get_message_content(msg: AnyMessage) -> str:
    if isinstance(msg, (HumanMessage, SystemMessage)):
        return msg.content if isinstance(msg.content, str) else str(msg.content)
    return str(getattr(msg, "content", "")) if hasattr(msg, "content") else ""


def _resolve_tool_selector(name: str, tools: Sequence[BaseTool]) -> list[str]:
    """Prefer registered identities and literal display labels over sanitized aliases."""
    registered = {tool.name for tool in tools}
    if name in registered:
        return [name]

    labels = {
        tool.name: tool.metadata["display_name"]
        for tool in tools
        if isinstance(tool.metadata, dict)
        and isinstance(tool.metadata.get("display_name"), str)
    }
    matches = [key for key, label in labels.items() if label == name]
    if matches:
        return matches

    model_name = sanitize_tool_name(name)
    if model_name in registered:
        return [model_name]
    legacy_name = sanitize_tool_name(name, is_fragment=True)
    if legacy_name in registered:
        return [legacy_name]
    if not tools and legacy_name != model_name:
        return [legacy_name, model_name]
    matches = [
        tool.name
        for tool in tools
        if sanitize_tool_name(tool.name, is_fragment=True) == legacy_name
    ]
    if matches:
        return matches
    return [
        key for key, label in labels.items() if sanitize_tool_name(label) == model_name
    ] or [model_name]


def _sanitize_selector_tool_names(
    selector: GuardrailSelector, tools: Sequence[BaseTool] = ()
) -> GuardrailSelector:
    """Resolve Tool-scope selectors to the identities used for dispatch."""
    if GuardrailScope.TOOL in selector.scopes and selector.match_names is not None:
        selector.match_names = [
            tool_name
            for name in selector.match_names
            for tool_name in _resolve_tool_selector(name, tools)
        ]

    return selector
