"""Tool-related utility functions."""

import re
from collections.abc import Collection, Iterable
from typing import Any, cast

from langchain_core.messages import ToolMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.constants import TAG_HIDDEN, TAG_NOSTREAM
from uipath.agent.models.agent import TaskTitle, TextBuilderTaskTitle
from uipath.agent.utils.text_tokens import build_string_from_tokens

# Folder values the designer stores for solution-local resources
SOLUTION_LOCAL_FOLDER_PLACEHOLDERS = frozenset({"solution_folder", ".", ""})


RESOURCE_ID_METADATA_KEY = "resource_id"


def stamp_resource_id(tools: Iterable[BaseTool], resource: Any) -> None:
    """Record the agent.json resource each tool was built from.

    Args:
        tools: The tools built from ``resource``.
        resource: The resource config; its ``id`` may live in pydantic extras.
    """
    resource_id = getattr(resource, "id", None)
    if not isinstance(resource_id, str) or not resource_id:
        return
    for tool in tools:
        tool.metadata = {**(tool.metadata or {}), RESOURCE_ID_METADATA_KEY: resource_id}


def sanitize_tool_name(name: str) -> str:
    """Sanitize tool name for LLM compatibility (alphanumeric, underscore, hyphen only, max 64 chars)."""
    trim_whitespaces = "_".join(name.split())
    sanitized_tool_name = re.sub(r"[^a-zA-Z0-9_-]", "", trim_whitespaces)
    sanitized_tool_name = sanitized_tool_name[:64]
    return sanitized_tool_name


UNKNOWN_TOOL_FALLBACK_NAME = "unknown_tool"


def to_replayable_tool_name(name: str, avoid: Collection[str] = frozenset()) -> str:
    """Return a tool name that providers accept, falling back when nothing valid remains.

    A name that would take one of ``avoid`` becomes ``unknown_tool``, or
    ``unknown_tool_2``, ``unknown_tool_3``, ... when that is also avoided. The
    result is deterministic, so the same inputs always give the same name.

    Args:
        name: The tool name the model called.
        avoid: Names the result must not take, such as the tools the model was
            given. Callers pass it only for names that are not among them.

    Returns:
        A name matching ``^[a-zA-Z0-9_-]{1,64}$`` that is not in ``avoid``.
    """
    base = sanitize_tool_name(name) or UNKNOWN_TOOL_FALLBACK_NAME
    if base not in avoid:
        return base
    candidate = UNKNOWN_TOOL_FALLBACK_NAME
    suffix = 2
    while candidate in avoid:
        candidate = f"{UNKNOWN_TOOL_FALLBACK_NAME}_{suffix}"
        suffix += 1
    return candidate


def unknown_tool_message(tool_name: str, tool_call_id: str) -> ToolMessage:
    """Build the tool error that answers a call to a tool the model was not given.

    Args:
        tool_name: The replayed tool name, used in the error text and as the
            ToolMessage name.
        tool_call_id: The id of the tool call to answer.

    Returns:
        An error-status ToolMessage for the call.
    """
    return ToolMessage(
        content=f"Error: {tool_name} is not a valid tool. Call only the tools you were given.",
        tool_call_id=tool_call_id,
        name=tool_name,
        status="error",
    )


def sanitize_dict_for_serialization(args: dict[str, Any]) -> dict[str, Any]:
    """Convert Pydantic models in args to dicts."""
    converted_args: dict[str, Any] = {}
    for key, value in args.items():
        # handle Pydantic model
        if hasattr(value, "model_dump"):
            converted_args[key] = value.model_dump()

        elif isinstance(value, list):
            # handle list of Pydantic models
            converted_list = []
            for item in value:
                if hasattr(item, "model_dump"):
                    converted_list.append(item.model_dump())
                elif hasattr(item, "value"):
                    converted_list.append(item.value)
                else:
                    converted_list.append(item)
            converted_args[key] = converted_list

        # handle enum-like objects with value attribute
        elif hasattr(value, "value"):
            converted_args[key] = value.value

        # handle regular value or unexpected type
        else:
            converted_args[key] = value
    return converted_args


def config_without_streaming(config: RunnableConfig | None) -> RunnableConfig:
    """Return a RunnableConfig with `TAG_NOSTREAM` appended to its tags, so
    LangGraph's StreamMessagesHandler skips this LLM call.

    Used for internal LLM calls (e.g. structured-output extraction,
    attachment analysis) to prevent their responses from leaking into
    the conversation stream for conversational agents.
    """
    new_config = cast(RunnableConfig, dict(config) if config else {})
    new_config["tags"] = [*(new_config.get("tags") or []), TAG_NOSTREAM]
    return new_config


def config_hiding_inner_graph(config: RunnableConfig | None = None) -> RunnableConfig:
    """Return a RunnableConfig that keeps a tool's own inner graph out of the chat.

    A tool that runs its own LangGraph graph (e.g. the Data Fabric tool's text-to-SQL
    sub-agent) runs it under the agent's run, so the runtime's
    ``stream(subgraphs=True)`` sees the inner graph's messages as the agent's: its
    tool calls (``execute_sql``) reach the conversation and come back as history,
    and the outer model then calls a tool it was never given (ROUTING_ERROR).

    LangGraph's StreamMessagesHandler emits messages on two paths, so both tags
    are needed: ``TAG_NOSTREAM`` drops the inner model's messages (its tool
    calls) and ``TAG_HIDDEN`` drops the inner nodes' outputs (its tool results).
    The trace spans of the inner run are not affected.

    Only for a graph the tool owns: ``TAG_HIDDEN`` also stops the inner graph's
    tasks from streaming state updates and interrupts.
    """
    new_config = config_without_streaming(config)
    new_config["tags"] = [*(new_config.get("tags") or []), TAG_HIDDEN]
    return new_config


def resolve_task_title(
    task_title: TaskTitle | str | None,
    agent_input: dict[str, Any],
    default_title: str = "Escalation Task",
) -> str:
    """Resolve task title based on channel configuration."""
    if isinstance(task_title, TextBuilderTaskTitle):
        return build_string_from_tokens(task_title.tokens, agent_input)

    if isinstance(task_title, str):
        return task_title

    return default_title
