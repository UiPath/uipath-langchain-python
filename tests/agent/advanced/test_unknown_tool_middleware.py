"""A call to a tool the model was not given is answered with a tool error.

Not mocked: the behaviour lives in how deepagents composes our middleware around
its tool node, so only a real graph exercises it.
"""

import asyncio
import re
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.types import Command

from uipath_langchain.agent.advanced import unknown_tool_middleware
from uipath_langchain.agent.advanced.agent import create_advanced_agent
from uipath_langchain.agent.advanced.unknown_tool_middleware import (
    UnknownToolMiddleware,
)

_VALID_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class _Model(GenericFakeChatModel):
    model_name: str = "test-model"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": "openai", "ls_model_name": self.model_name}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_Model":
        return self


def _call(*calls: tuple[str, dict[str, Any], str]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": n, "args": a, "id": i} for n, a, i in calls],
    )


def _weather(calls: list[str]) -> StructuredTool:
    def get_weather(city: str) -> str:
        calls.append(city)
        return "sunny"

    return StructuredTool.from_function(
        func=get_weather, name="get_weather", description="Get the weather."
    )


class _Recorder(AgentMiddleware[Any, Any]):
    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        self.names.append(request.tool_call["name"])
        return handler(request)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        self.names.append(request.tool_call["name"])
        return await handler(request)


def _run(
    script: list[AIMessage],
    middleware: list[AgentMiddleware[Any, Any]] | None = None,
    tool_calls: list[str] | None = None,
    tools: list[StructuredTool] | None = None,
) -> dict[str, Any]:
    model = _Model(messages=iter([*script, *[AIMessage(content="done")] * 10]))
    graph = create_advanced_agent(
        model=model,
        tools=tools
        if tools is not None
        else [_weather(tool_calls if tool_calls is not None else [])],
        middleware=middleware or [],
    )
    payload = {"messages": [{"role": "user", "content": "go"}]}
    return asyncio.run(graph.ainvoke(payload))


def _tool_messages(result: dict[str, Any]) -> dict[str, ToolMessage]:
    return {m.tool_call_id: m for m in result["messages"] if isinstance(m, ToolMessage)}


def _ai_names(result: dict[str, Any]) -> list[str]:
    return [
        c["name"]
        for m in result["messages"]
        if isinstance(m, AIMessage)
        for c in m.tool_calls
    ]


def test_unknown_tool_gets_a_tool_error_and_a_valid_name() -> None:
    result = _run([_call(("Slack Notifier", {}, "c1"))])

    answer = _tool_messages(result)["c1"]
    assert answer.status == "error"
    assert answer.name == "Slack_Notifier"
    assert answer.content == (
        "Error: Slack_Notifier is not a valid tool. Call only the tools you were given."
    )
    assert _ai_names(result) == ["Slack_Notifier"]
    assert all(_VALID_NAME.match(n) for n in _ai_names(result))
    assert result["messages"][-1].content == "done"


def test_name_without_valid_characters_falls_back() -> None:
    result = _run([_call(("知识库", {}, "c1"))])

    assert _tool_messages(result)["c1"].name == "unknown_tool"
    assert _ai_names(result) == ["unknown_tool"]


def test_valid_unknown_name_keeps_its_message() -> None:
    result = _run([_call(("foo", {}, "c1"))])

    assert "foo is not a valid tool" in str(_tool_messages(result)["c1"].content)
    assert _ai_names(result) == ["foo"]


def test_parallel_unknown_calls_all_get_valid_names() -> None:
    result = _run(
        [
            _call(
                ("Slack Notifier", {}, "c1"),
                ("get_weather", {"city": "Paris"}, "c2"),
                ("Jira Bot", {}, "c3"),
                ("2nd lookup", {}, "c4"),
            )
        ]
    )

    answers = _tool_messages(result)
    assert _ai_names(result) == [
        "Slack_Notifier",
        "get_weather",
        "Jira_Bot",
        "_2nd_lookup",
    ]
    assert answers["c4"].name == "_2nd_lookup"
    assert answers["c4"].status == "error"
    assert [answers[i].status for i in ("c1", "c2", "c3")] == [
        "error",
        "success",
        "error",
    ]
    assert answers["c2"].content == "sunny"


def test_parallel_replacements_are_identical() -> None:
    ai_message = _call(
        ("Slack Notifier", {}, "c1"),
        ("Jira Bot", {}, "c2"),
        ("github.search", {}, "c3"),
    )
    ai_message.id = "ai1"
    state = {"messages": [ai_message]}
    runtime = SimpleNamespace(tools=[SimpleNamespace(name="github.search")])
    middleware = UnknownToolMiddleware()

    def answer(call_id: str) -> Command[Any]:
        call = next(c for c in ai_message.tool_calls if c["id"] == call_id)
        request: Any = SimpleNamespace(
            tool=None, tool_call=call, state=state, runtime=runtime
        )
        result = middleware.wrap_tool_call(request, lambda r: pytest.fail("called"))
        assert isinstance(result, Command)
        return result

    first, second = answer("c1").update, answer("c2").update
    assert isinstance(first, dict) and isinstance(second, dict)

    first_ai, second_ai = first["messages"][0], second["messages"][0]
    assert first_ai.id == second_ai.id == "ai1"
    assert first_ai.tool_calls == second_ai.tool_calls
    assert [c["name"] for c in first_ai.tool_calls] == [
        "Slack_Notifier",
        "Jira_Bot",
        "github.search",
    ]
    assert [m.tool_call_id for m in (first["messages"][1], second["messages"][1])] == [
        "c1",
        "c2",
    ]


def test_other_tool_middleware_is_skipped_for_unknown_calls_only() -> None:
    recorder = _Recorder()
    calls: list[str] = []

    _run(
        [
            _call(("Slack Notifier", {}, "c1")),
            _call(("get_weather", {"city": "Paris"}, "c2")),
        ],
        middleware=[recorder],
        tool_calls=calls,
    )

    assert recorder.names == ["get_weather"]
    assert calls == ["Paris"]


def test_known_tool_runs_normally() -> None:
    calls: list[str] = []

    result = _run([_call(("get_weather", {"city": "Paris"}, "c1"))], tool_calls=calls)

    assert calls == ["Paris"]
    assert _tool_messages(result)["c1"].content == "sunny"


def test_subagent_unknown_tool_is_answered() -> None:
    result = _run(
        [
            _call(
                (
                    "task",
                    {"description": "go", "subagent_type": "general-purpose"},
                    "t1",
                )
            ),
            _call(("Slack Notifier", {}, "s1")),
        ]
    )

    task_result = _tool_messages(result)["t1"]
    assert task_result.status != "error"
    assert result["messages"][-1].content == "done"


def test_disclosed_skill_tool_is_passed_to_the_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        unknown_tool_middleware,
        "disclosed_skill_tool_names",
        lambda state: frozenset({"skill_tool"}),
    )
    call = {"name": "skill_tool", "args": {}, "id": "c1"}
    request: Any = SimpleNamespace(
        tool=None, tool_call=call, state={}, runtime=SimpleNamespace(tools=[])
    )
    sentinel = ToolMessage(content="ok", tool_call_id="c1")

    result = UnknownToolMiddleware().wrap_tool_call(request, lambda r: sentinel)

    assert result is sentinel


def _search(calls: list[str]) -> StructuredTool:
    def search(query: str) -> str:
        calls.append(query)
        return "found"

    return StructuredTool.from_function(
        func=search, name="github.search", description="Search GitHub."
    )


def test_registered_calls_keep_their_names() -> None:
    calls: list[str] = []

    result = _run(
        [_call(("github.search", {"query": "x"}, "c1"), ("Slack Notifier", {}, "c2"))],
        tools=[_search(calls), _weather([])],
    )

    answers = _tool_messages(result)
    assert _ai_names(result) == ["github.search", "Slack_Notifier"]
    assert calls == ["x"]
    assert answers["c1"].status == "success"
    assert answers["c2"].name == "Slack_Notifier"
    assert answers["c2"].status == "error"


def test_unknown_name_sanitized_to_a_registered_tool_uses_fallback() -> None:
    result = _run([_call(("get weather", {}, "c1"))])

    answer = _tool_messages(result)["c1"]
    assert _ai_names(result) == ["unknown_tool"]
    assert answer.name == "unknown_tool"
    assert "unknown_tool is not a valid tool" in str(answer.content)


def test_fallback_avoids_deepagents_builtin_names() -> None:
    result = _run([_call(("read file", {}, "c1"))])

    assert _ai_names(result) == ["unknown_tool"]
    assert _tool_messages(result)["c1"].name == "unknown_tool"
