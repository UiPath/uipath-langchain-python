"""The query of an internal tool that takes it from its ``settings.query``."""

from collections.abc import Mapping
from typing import Any, NoReturn

from jsonpath_ng.exceptions import JsonPathParserError  # type: ignore[import-untyped]
from langchain_core.tools import ToolException
from uipath.agent.models.agent import (
    AgentContextQuerySetting,
    AgentToolArgumentProperties,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.tools.schema_editing import parse_jsonpath_segments


def is_query_empty(query: Any) -> bool:
    """Whether a resolved query has no text to send."""
    return not isinstance(query, str) or not query.strip()


def _binds_query(
    argument_properties: Mapping[str, AgentToolArgumentProperties],
) -> bool:
    for path in argument_properties:
        try:
            if parse_jsonpath_segments(path) == ["query"]:
                return True
        except JsonPathParserError:
            continue
    return False


def raise_empty_query_error(
    tool_name: str,
    query_setting: AgentContextQuerySetting | None,
    argument_properties: Mapping[str, AgentToolArgumentProperties],
    task_hint: str,
) -> NoReturn:
    """Raise a tool error the LLM can correct, or a configuration error.

    The query is the author's when it is a static value or bound to an agent
    input: an empty one fails the run as a user error naming the tool and its
    query setting. Otherwise the LLM wrote it and gets a tool error to retry.

    Args:
        tool_name: The tool's name, as the author sees it.
        query_setting: The tool's ``settings.query``.
        argument_properties: The tool's argument bindings, the query's included.
        task_hint: What the LLM should put in the query.

    Raises:
        AgentRuntimeError: The author's query is empty (category USER).
        ToolException: The LLM's query is empty.
    """
    if query_setting and query_setting.variant == "static":
        detail = (
            f"The query configured for tool '{tool_name}' is empty. "
            "Set it in the tool settings."
        )
    elif query_setting and query_setting.variant == "argument":
        input_name = (query_setting.value or "").strip("{}")
        detail = (
            f"The query of tool '{tool_name}' takes its value from the agent "
            f"input '{input_name}', which is empty. Give that input a value, or "
            "change the query in the tool settings."
        )
    elif _binds_query(argument_properties):
        detail = (
            f"The query configured for tool '{tool_name}' has no value. Set it in "
            "the tool settings, or give a value to the agent input it uses."
        )
    else:
        raise ToolException(
            f"Argument 'query' is empty. {task_hint} Then call the tool again."
        )
    raise AgentRuntimeError(
        code=AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT,
        title="Tool query is empty",
        detail=detail,
        category=UiPathErrorCategory.USER,
    )
