"""Tests for query_setting.py module."""

import pytest
from langchain_core.tools import ToolException
from uipath.agent.models.agent import (
    AgentContextQuerySetting,
    AgentToolStaticArgumentProperties,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.tools.internal_tools.query_setting import (
    is_query_empty,
    raise_empty_query_error,
)

_HINT = "Describe the task."


@pytest.mark.parametrize(
    ("query", "empty"),
    [(None, True), ("", True), (" \n\t", True), (42, True), ("find x", False)],
)
def test_is_query_empty(query: object, empty: bool) -> None:
    assert is_query_empty(query) is empty


@pytest.mark.parametrize(
    "setting",
    [None, AgentContextQuerySetting(variant="dynamic", description="d")],
    ids=["no-setting", "dynamic"],
)
def test_llm_written_query_is_a_tool_error(
    setting: AgentContextQuerySetting | None,
) -> None:
    with pytest.raises(ToolException) as exc_info:
        raise_empty_query_error("my_tool", setting, {}, _HINT)

    assert str(exc_info.value) == (
        "Argument 'query' is empty. Describe the task. Then call the tool again."
    )


def test_unparseable_argument_path_is_ignored() -> None:
    bindings = {"$[": AgentToolStaticArgumentProperties(value="", is_sensitive=False)}

    with pytest.raises(ToolException):
        raise_empty_query_error("my_tool", None, bindings, _HINT)


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        (AgentContextQuerySetting(variant="static", value=""), "tool settings"),
        (
            AgentContextQuerySetting(variant="argument", value="{{task}}"),
            "agent input 'task'",
        ),
        (AgentContextQuerySetting(variant="argument"), "agent input ''"),
    ],
    ids=["static", "argument", "argument-without-path"],
)
def test_author_query_setting_is_a_user_error(
    setting: AgentContextQuerySetting, expected: str
) -> None:
    with pytest.raises(AgentRuntimeError) as exc_info:
        raise_empty_query_error("my_tool", setting, {}, _HINT)

    error = exc_info.value.error_info
    assert error.category == UiPathErrorCategory.USER
    assert "'my_tool'" in error.detail
    assert expected in error.detail


@pytest.mark.parametrize(
    "path", ["query", "$.query", "$['query']"], ids=["bare", "dot", "bracket"]
)
def test_query_bound_by_argument_properties_is_a_user_error(path: str) -> None:
    bindings = {path: AgentToolStaticArgumentProperties(value="", is_sensitive=False)}

    with pytest.raises(AgentRuntimeError) as exc_info:
        raise_empty_query_error("my_tool", None, bindings, _HINT)

    error = exc_info.value.error_info
    assert error.category == UiPathErrorCategory.USER
    assert "'my_tool'" in error.detail
