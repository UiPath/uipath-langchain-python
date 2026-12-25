"""Agents called over A2A can be simulated in an evaluation."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from uipath.agent.models.agent import (
    AgentA2aResourceConfig,
    AgentConversationalAgentToolResourceConfig,
)
from uipath.eval.mocks import UiPathMockRuntime
from uipath.eval.mocks._mocker import UiPathMockResponseGenerationError
from uipath.eval.mocks._types import MockingContext, MockitoMockingStrategy

from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.a2a import (
    create_a2a_tools_and_clients,
    create_conversational_agent_tools_and_clients,
)

AGENT_NAME = "Travel Agent"


def _remote_tool() -> tuple[BaseTool, Any]:
    resource = AgentA2aResourceConfig.model_validate(
        {
            "$resourceType": "a2a",
            "id": "remote-1",
            "name": AGENT_NAME,
            "description": "Books trips",
            "slug": "travel-agent",
            "folderPath": "Shared",
            "isActive": True,
        }
    )
    tools, clients = create_a2a_tools_and_clients([resource])
    return tools[0], clients[0]


def _conversational_tool(mode: str = "multiple") -> tuple[BaseTool, Any]:
    resource = AgentConversationalAgentToolResourceConfig.model_validate(
        {
            "$resourceType": "tool",
            "type": "ConversationalAgent",
            "id": "conversational-1",
            "name": AGENT_NAME,
            "description": "Books trips",
            "inputSchema": {"type": "object", "properties": {}},
            "properties": {"processName": AGENT_NAME, "folderPath": "Shared"},
            "settings": {"conversationMode": mode},
        }
    )
    tools, clients = create_conversational_agent_tools_and_clients(
        [resource], is_conversational=False
    )
    return tools[0], clients[0]


async def _simulated(
    call: Any, *, reply: Any = None, error: Any = None, name: str = AGENT_NAME
) -> Any:
    answer = (
        {"type": "raise", "value": error}
        if error
        else {"type": "return", "value": reply}
    )
    behavior = {"function": name, "then": [answer]}
    context = MockingContext(
        name="row",
        inputs={},
        strategy=MockitoMockingStrategy.model_validate({"config": [behavior]}),
    )

    async def execute(*_: Any) -> Any:
        return await call()

    return await UiPathMockRuntime(MagicMock(execute=execute), context).execute({})


async def _call_in_graph(
    tool: Any, storage: dict[str, Any] | None = None, **args: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    call = {"name": tool.name, "args": {"message": "hi", **args}, "id": "call-1"}
    state = AgentGraphState(messages=[AIMessage(content="", tool_calls=[call])])
    if storage is not None:
        state.inner_state.tools_storage[tool.name] = storage
    command = await tool.awrapper(tool, call, state)
    return (
        json.loads(command.update["messages"][0].content),
        command.update["inner_state"]["tools_storage"][tool.name],
    )


@pytest.mark.parametrize("reply", [{"agent_response": "Booked."}, "Booked."])
@pytest.mark.parametrize("create", [_remote_tool, _conversational_tool])
async def test_simulated_agent_is_not_called(
    monkeypatch: pytest.MonkeyPatch, create: Any, reply: Any
) -> None:
    tool, client = create()
    connect = AsyncMock(side_effect=AssertionError("the agent was called"))
    monkeypatch.setattr(client, "get", connect)

    result, _ = await _simulated(
        lambda: _call_in_graph(tool),
        reply=reply,
    )

    assert result["agent_response"] == "Booked."
    connect.assert_not_called()


async def test_simulated_remote_agent_replies_with_a_completed_task() -> None:
    tool, _ = _remote_tool()

    result, stored = await _simulated(
        lambda: _call_in_graph(tool, {"task_id": "t1", "context_id": "c1"}),
        reply="Booked.",
    )

    assert result == {"agent_response": "Booked.", "task_state": "completed"}
    assert stored == {"task_id": None, "context_id": "c1"}


@pytest.mark.parametrize(
    ("reply", "expected"),
    [({"trip": 7}, '{"trip": 7}'), (None, "No response received.")],
)
async def test_simulated_reply_of_another_shape_is_passed_as_text(
    reply: Any, expected: str
) -> None:
    tool, _ = _remote_tool()

    result, _ = await _simulated(
        lambda: _call_in_graph(tool),
        reply=reply,
    )

    assert result["agent_response"] == expected


@pytest.mark.parametrize("mode", ["single", "multiple"])
async def test_simulated_conversation_continues(mode: str) -> None:
    tool, _ = _conversational_tool(mode)

    async def two_calls() -> Any:
        first, storage = await _call_in_graph(tool)
        second, storage = await _call_in_graph(tool, storage, message="and a hotel")
        return first, second, storage

    first, second, storage = await _simulated(two_calls, reply="Booked.")

    assert first["task_state"] == "input_required"
    assert first["conversation_id"]
    assert second["conversation_id"] == first["conversation_id"]
    assert storage["current"] == first["conversation_id"]


@pytest.mark.parametrize("create", [_remote_tool, _conversational_tool])
async def test_agent_that_is_not_simulated_is_called(
    monkeypatch: pytest.MonkeyPatch, create: Any
) -> None:
    tool, client = create()
    connect = AsyncMock(side_effect=RuntimeError("no network"))
    monkeypatch.setattr(client, "get", connect)

    result, _ = await _simulated(
        lambda: _call_in_graph(tool),
        reply="Booked.",
        name="Another tool",
    )

    connect.assert_called()
    assert "Booked." not in json.dumps(result)


async def test_conversation_ids_are_the_same_on_every_run() -> None:
    tool, _ = _conversational_tool()

    async def two_conversations() -> Any:
        first, storage = await _call_in_graph(tool)
        second, storage = await _call_in_graph(tool, storage, new_conversation=True)
        return [first["conversation_id"], second["conversation_id"]], storage

    ids, storage = await _simulated(two_conversations, reply="Booked.")
    repeated_ids, _ = await _simulated(two_conversations, reply="Booked.")

    assert ids[0] != ids[1]
    assert set(storage["conversations"]) == set(ids)
    assert repeated_ids == ids


@pytest.mark.parametrize("create", [_remote_tool, _conversational_tool])
async def test_failed_simulation_fails_the_run_without_calling_the_agent(
    monkeypatch: pytest.MonkeyPatch, create: Any
) -> None:
    tool, client = create()
    connect = AsyncMock()
    monkeypatch.setattr(client, "get", connect)

    with pytest.raises(UiPathMockResponseGenerationError):
        await _simulated(lambda: _call_in_graph(tool), error=ValueError("no reply"))

    connect.assert_not_called()
