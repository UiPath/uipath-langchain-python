"""Agents called over A2A can be simulated in an evaluation."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from a2a.helpers import new_text_message
from a2a.types import Role
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from uipath.agent.models.agent import (
    AgentA2aResourceConfig,
    AgentConversationalAgentToolResourceConfig,
)
from uipath.eval._helpers.evaluators_helpers import (
    extract_tool_calls,
    extract_tool_calls_outputs,
)
from uipath.eval.evaluators import ToolCallCountEvaluator
from uipath.eval.mocks import UiPathMockRuntime
from uipath.eval.mocks._mocker import UiPathMockResponseGenerationError
from uipath.eval.mocks._types import MockingContext, MockitoMockingStrategy
from uipath.eval.models import WorkloadExecution

from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.a2a import (
    create_a2a_tools_and_clients,
    create_conversational_agent_tools_and_clients,
)
from uipath_langchain.agent.tools.a2a.long_running import A2aCallOutcome

AGENT_NAME = "Travel Agent"
A2A = "uipath_langchain.agent.tools.a2a"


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


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "get_tracer", provider.get_tracer)
    return exporter


@pytest.mark.parametrize("create", [_remote_tool, _conversational_tool])
async def test_evaluators_see_a_simulated_call_once(
    spans: InMemorySpanExporter, create: Any
) -> None:
    tool, _ = create()

    result, _ = await _simulated(lambda: _call_in_graph(tool), reply="Booked.")

    finished = spans.get_finished_spans()
    (called,) = extract_tool_calls(finished)
    assert (called.name, called.args) == ("Travel_Agent", {"message": "hi"})
    (output,) = extract_tool_calls_outputs(finished)
    assert json.loads(output.output) == result


@pytest.mark.parametrize("create", [_remote_tool, _conversational_tool])
async def test_the_call_of_a_canvas_tool_has_its_id(
    spans: InMemorySpanExporter, create: Any
) -> None:
    tool, _ = create()
    tool.metadata["tool_id"] = "node-1"

    await _simulated(lambda: _call_in_graph(tool), reply="Booked.")

    (called,) = extract_tool_calls(spans.get_finished_spans())
    assert called.id == "node-1"


@pytest.mark.parametrize("create", [_remote_tool, _conversational_tool])
@pytest.mark.parametrize("key", ["node-1", "Travel_Agent"])
async def test_criteria_name_the_call_of_a_canvas_tool_by_id_or_name(
    spans: InMemorySpanExporter, create: Any, key: str
) -> None:
    tool, _ = create()
    tool.metadata["tool_id"] = "node-1"
    await _simulated(lambda: _call_in_graph(tool), reply="Booked.")

    evaluator = ToolCallCountEvaluator.model_validate(
        {"id": "count", "evaluatorConfig": {"name": "count"}}
    )
    result = await evaluator.validate_and_evaluate_criteria(
        WorkloadExecution(
            agent_input={},
            workload_trace=spans.get_finished_spans(),
            workload_output={},
        ),
        {"toolCallsCount": {key: ("==", 1)}},
    )

    assert result.score == 1.0


@pytest.mark.parametrize("create", [_remote_tool, _conversational_tool])
async def test_a_suspended_call_counts_when_it_ends(
    monkeypatch: pytest.MonkeyPatch, spans: InMemorySpanExporter, create: Any
) -> None:
    tool, client = create()
    monkeypatch.setattr(client, "get", AsyncMock(side_effect=GraphInterrupt()))

    # The remote agent's own request catches only errors, so both raise from here.
    monkeypatch.setattr(
        f"{A2A}.a2a_tool._send_a2a_message", AsyncMock(side_effect=GraphInterrupt())
    )
    with pytest.raises(GraphInterrupt):
        await _call_in_graph(tool)

    finished = spans.get_finished_spans()
    assert [s.name for s in finished] == [AGENT_NAME, "Tool call - Travel_Agent"]
    assert finished[0].parent and finished[1].context
    assert finished[0].parent.span_id == finished[1].context.span_id
    assert extract_tool_calls(finished) == []


@pytest.mark.parametrize("create", [_remote_tool, _conversational_tool])
async def test_a_resumed_call_counts_once(
    monkeypatch: pytest.MonkeyPatch, spans: InMemorySpanExporter, create: Any
) -> None:
    tool, client = create()
    monkeypatch.setattr(client, "get", AsyncMock())

    async def suspend_then_reply(*_: Any) -> A2aCallOutcome:
        interrupt("poll")
        return A2aCallOutcome(new_text_message("Booked.", role=Role.ROLE_AGENT))

    for module in ("a2a_tool", "conversational_agent_tool"):
        monkeypatch.setattr(f"{A2A}.{module}.send_and_wait", suspend_then_reply)

    async def call_tool(state: AgentGraphState) -> Any:
        message = state.messages[-1]
        assert isinstance(message, AIMessage)
        return await tool.awrapper(tool, message.tool_calls[0], state)

    graph = (
        StateGraph(AgentGraphState)
        .add_node("tool", call_tool)
        .add_edge(START, "tool")
        .compile(checkpointer=InMemorySaver())
    )
    call = {"name": tool.name, "args": {"message": "hi"}, "id": "call-1"}
    thread: Any = {"configurable": {"thread_id": "1"}}

    await graph.ainvoke(
        AgentGraphState(messages=[AIMessage(content="", tool_calls=[call])]), thread
    )
    assert extract_tool_calls(spans.get_finished_spans()) == []

    result = await graph.ainvoke(Command(resume="woken"), thread)

    finished = spans.get_finished_spans()
    assert [s.name for s in finished].count("Tool call - Travel_Agent") == 2
    (called,) = extract_tool_calls(finished)
    assert (called.name, called.args) == ("Travel_Agent", {"message": "hi"})
    (output,) = extract_tool_calls_outputs(finished)
    assert output.output == result["messages"][-1].content
    assert json.loads(output.output)["agent_response"] == "Booked."


async def test_a_failed_call_counts(spans: InMemorySpanExporter) -> None:
    tool, _ = _remote_tool()

    with pytest.raises(UiPathMockResponseGenerationError):
        await _simulated(lambda: _call_in_graph(tool), error=ValueError("no reply"))

    (span,) = spans.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert [c.name for c in extract_tool_calls([span])] == ["Travel_Agent"]
