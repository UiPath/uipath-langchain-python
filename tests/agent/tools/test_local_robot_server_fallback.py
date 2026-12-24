"""The server call that replaces a local robot call the client couldn't start.

The client ends local call A and reports that it couldn't run it locally with the endToolCall
field ``localExecutionUnavailable: true``. The chat bridge hands it to the runtime as
``local_execution_unavailable``. The runtime then starts server call B (``<A>_server``) before
the resumed tool runs, the tool's server result ends B, and the LLM's copy of that result notes
the fallback.
"""

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from uipath.agent.models.agent import (
    AgentProcessToolProperties,
    AgentProcessToolResourceConfig,
    AgentToolType,
)
from uipath.core.chat import UiPathConversationMessageEvent
from uipath.core.guardrails import GuardrailValidationResultType
from uipath.platform.guardrails import BuiltInValidatorGuardrail
from uipath.platform.orchestrator import Job
from uipath.runtime import (
    UiPathRuntimeResult,
    UiPathRuntimeStatus,
    UiPathStreamOptions,
)
from uipath.runtime.events import UiPathRuntimeMessageEvent

from tests.agent.guardrails.test_guardrail_nodes import _patch_uipath
from uipath_langchain.agent.guardrails.actions import BlockAction
from uipath_langchain.agent.react.guardrails.guardrails_subgraph import (
    create_tool_guardrails_subgraph,
)
from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.react.utils import (
    extract_current_tool_call_index,
    find_latest_ai_message,
)
from uipath_langchain.agent.tools.local_robot import (
    SERVER_FALLBACK_TOOL_CALL_SUFFIX,
    UIPATH_LOCAL_ROBOT_AVAILABLE_INPUT_KEY,
    UIPATH_LOCAL_ROBOT_PROCESSES_INPUT_KEY,
    is_local_execution_fallback,
    parse_local_robot_inputs,
    server_fallback_tool_call_id,
)
from uipath_langchain.agent.tools.process_tool import create_process_tool
from uipath_langchain.agent.tools.tool_node import (
    UiPathToolNode,
    wrap_tools_with_error_handling,
)
from uipath_langchain.chat.hitl import (
    IS_CONVERSATIONAL_CLIENT_SIDE_TOOL,
    REQUIRE_CONVERSATIONAL_CONFIRMATION,
)
from uipath_langchain.runtime import UiPathLangGraphRuntime
from uipath_langchain.runtime.conversational import ConversationalLocalRobot
from uipath_langchain.runtime.messages import (
    STORAGE_KEY_SERVER_FALLBACK_CALLS,
    UiPathChatMessagesMapper,
)
from uipath_langchain.runtime.storage import SqliteResumableStorage

SAVE_NOTE = {
    "toolName": "Save note",
    "processName": "Save note to my computer",
    "releaseKey": "c1a2b3c4-0000-4000-8000-000000000001",
    "folderKey": "folder-key-1",
    "folderPath": "Shared/Agents",
}

UNAVAILABLE = {
    "output": {"code": "LocalRobotUnavailable", "reason": "robot-unavailable"},
    "is_error": True,
    "cancelled": None,
    "metadata": None,
    "local_execution_unavailable": True,
    "timestamp": None,
    "tool_call_id": "call-1",
}


def save_note_resource() -> AgentProcessToolResourceConfig:
    return AgentProcessToolResourceConfig(
        type=AgentToolType.PROCESS,
        name="Save note",
        description="Save a note to the user's computer",
        input_schema={"type": "object", "properties": {"in_Text": {"type": "string"}}},
        output_schema={
            "type": "object",
            "properties": {"out_MachineName": {"type": "string"}},
        },
        properties=AgentProcessToolProperties(
            process_name="Save note to my computer",
            folder_path="Shared/Agents",
        ),
    )


def local_inputs() -> dict[str, Any]:
    return {
        UIPATH_LOCAL_ROBOT_AVAILABLE_INPUT_KEY: True,
        UIPATH_LOCAL_ROBOT_PROCESSES_INPUT_KEY: [SAVE_NOTE],
    }


def create_mock_storage(values: dict[str, Any] | None = None) -> MagicMock:
    store: dict[str, Any] = dict(values or {})
    storage = MagicMock()

    async def get_value(runtime_id, namespace, key):
        return store.get(key)

    async def set_value(runtime_id, namespace, key, value):
        store[key] = value

    storage.get_value = AsyncMock(side_effect=get_value)
    storage.set_value = AsyncMock(side_effect=set_value)
    storage.store = store
    return storage


def tool_call_events(events: list[Any]) -> list[tuple[str, str]]:
    """(kind, tool_call_id) for each tool call event, in order."""
    out: list[tuple[str, str]] = []
    for event in events:
        if not isinstance(event, UiPathRuntimeMessageEvent):
            continue
        payload = event.payload
        if not isinstance(payload, UiPathConversationMessageEvent):
            continue
        tool_call = payload.tool_call
        if tool_call is None:
            continue
        for kind in ("start", "executing", "end"):
            if getattr(tool_call, kind, None) is not None:
                out.append((kind, tool_call.tool_call_id))
    return out


def find_tool_call(events: list[Any], kind: str, tool_call_id: str) -> Any:
    for event in events:
        payload = getattr(event, "payload", None)
        tool_call = getattr(payload, "tool_call", None)
        if tool_call is not None and tool_call.tool_call_id == tool_call_id:
            value = getattr(tool_call, kind, None)
            if value is not None:
                return payload, value
    raise AssertionError(f"no {kind} event for {tool_call_id}")


def message_ends(events: list[Any]) -> list[str]:
    return [
        e.payload.message_id
        for e in events
        if isinstance(e, UiPathRuntimeMessageEvent)
        and isinstance(e.payload, UiPathConversationMessageEvent)
        and e.payload.end is not None
    ]


class TestFallbackDetection:
    def test_detects_the_explicit_local_execution_unavailable_flag(self):
        assert is_local_execution_fallback(UNAVAILABLE)

    def test_an_end_without_the_flag_is_final(self):
        # A local failure, even one that looks like the display output, never runs on the server.
        assert not is_local_execution_fallback(
            {"is_error": True, "output": "Write Text File failed"}
        )
        assert not is_local_execution_fallback(
            {"is_error": True, "output": {"code": "LocalRobotUnavailable"}}
        )
        assert not is_local_execution_fallback(
            {"is_error": False, "output": {"out_FilePath": "x"}}
        )

    def test_only_an_exact_true_flag_counts(self):
        for value in (False, "true", 1, None):
            assert not is_local_execution_fallback(
                {"local_execution_unavailable": value}
            )
        assert not is_local_execution_fallback(None)

    def test_a_cancelled_end_is_final_even_with_the_flag(self):
        assert not is_local_execution_fallback({**UNAVAILABLE, "cancelled": True})


class TestMapperServerFallback:
    @pytest.mark.asyncio
    async def test_starts_the_server_call_on_the_local_calls_message(self):
        storage = create_mock_storage({"tool_call_map": {"call-1": "msg-1"}})
        mapper = UiPathChatMessagesMapper("rt", storage)

        mapped = await mapper.map_server_fallback_start_events(
            "call-1", "Save_note", {"in_Text": "hi"}
        )

        assert mapped is not None
        server_id, events = mapped
        assert server_id == "call-1_server"
        start_call, executing_call = events[0].tool_call, events[1].tool_call
        assert start_call is not None and start_call.start is not None
        assert executing_call is not None and executing_call.executing is not None
        start = start_call.start
        assert events[0].message_id == "msg-1"
        assert start_call.tool_call_id == "call-1_server"
        assert start.tool_name == "Save_note"
        assert start.input == {"in_Text": "hi"}
        assert start.is_client_side_tool is None
        assert start.metadata is None
        assert start.local_execution is None
        assert executing_call.executing.input == {"in_Text": "hi"}
        # The local call keeps its message mapping, for the final result.
        assert storage.store["tool_call_map"] == {"call-1": "msg-1"}

    @pytest.mark.asyncio
    async def test_does_not_start_the_server_call_twice(self):
        storage = create_mock_storage({"tool_call_map": {"call-1": "msg-1"}})
        mapper = UiPathChatMessagesMapper("rt", storage)

        await mapper.record_server_fallback_call("call-1", "call-1_server")

        assert (
            await mapper.map_server_fallback_start_events("call-1", "Save_note", {})
            is None
        )

    @pytest.mark.asyncio
    async def test_skips_an_unknown_local_call(self):
        mapper = UiPathChatMessagesMapper("rt", create_mock_storage())

        assert (
            await mapper.map_server_fallback_start_events("call-1", "Save_note", {})
            is None
        )

    @pytest.mark.asyncio
    async def test_the_server_result_ends_the_server_call(self):
        storage = create_mock_storage({"tool_call_map": {"call-1": "msg-1"}})
        mapper = UiPathChatMessagesMapper("rt", storage)
        await mapper.set_local_robot_processes(parse_local_robot_inputs(local_inputs()))
        await mapper.record_server_fallback_call("call-1", "call-1_server")

        events = await mapper.map_tool_message_to_events(
            ToolMessage(content='{"out_MachineName": "CLOUD"}', tool_call_id="call-1")
        )

        end_call = events[0].tool_call
        assert end_call is not None and end_call.end is not None
        assert end_call.tool_call_id == "call-1_server"
        assert end_call.end.output == {"out_MachineName": "CLOUD"}
        assert events[1].end is not None  # the message ends after its last call

    @pytest.mark.asyncio
    async def test_the_server_call_shows_the_job_output(self):
        storage = create_mock_storage({"tool_call_map": {"call-1": "msg-1"}})
        mapper = UiPathChatMessagesMapper("rt", storage)
        await mapper.set_local_robot_processes(parse_local_robot_inputs(local_inputs()))
        await mapper.record_server_fallback_call("call-1", "call-1_server")
        message = ToolMessage(
            content='{"out_MachineName": "CLOUD"}',
            tool_call_id="call-1",
        )

        events = await mapper.map_tool_message_to_events(message)

        end_call = events[0].tool_call
        assert end_call is not None and end_call.end is not None
        assert end_call.tool_call_id == "call-1_server"
        assert end_call.end.output == {"out_MachineName": "CLOUD"}

    @pytest.mark.asyncio
    async def test_a_faulted_server_job_shows_its_error_text(self):
        storage = create_mock_storage({"tool_call_map": {"call-1": "msg-1"}})
        mapper = UiPathChatMessagesMapper("rt", storage)
        await mapper.set_local_robot_processes(parse_local_robot_inputs(local_inputs()))
        await mapper.record_server_fallback_call("call-1", "call-1_server")
        message = ToolMessage(
            content="Job faulted",
            tool_call_id="call-1",
        )

        events = await mapper.map_tool_message_to_events(message)

        end_call = events[0].tool_call
        assert end_call is not None and end_call.end is not None
        assert end_call.end.output == "Job faulted"

    @pytest.mark.asyncio
    async def test_no_local_robot_tools_means_no_fallback_lookup(self):
        """Autonomous agents and conversational agents without local robot tools."""
        storage = create_mock_storage({"tool_call_map": {"call-1": "msg-1"}})
        mapper = UiPathChatMessagesMapper("rt", storage)

        events = await mapper.map_tool_message_to_events(
            ToolMessage(content="done", tool_call_id="call-1")
        )

        end_call = events[0].tool_call
        assert end_call is not None and end_call.tool_call_id == "call-1"
        read_keys = [c.args[2] for c in storage.get_value.call_args_list]
        assert STORAGE_KEY_SERVER_FALLBACK_CALLS not in read_keys


@asynccontextmanager
async def checkpointer():
    temp_db = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    temp_db.close()
    try:
        async with AsyncSqliteSaver.from_conn_string(temp_db.name) as memory:
            yield memory
    finally:
        if os.path.exists(temp_db.name):
            os.remove(temp_db.name)


def build_graph(
    is_conversational: bool, resource: AgentProcessToolResourceConfig | None = None
):
    """The agent asks for one Save_note call; the real process tool runs in the real tool node."""
    tool = create_process_tool(
        resource or save_note_resource(), is_conversational=is_conversational
    )

    def agent(state: AgentGraphState):
        return {
            "messages": [
                AIMessage(
                    content="",
                    id="msg-1",
                    tool_calls=[
                        {"name": tool.name, "args": {"in_Text": "hi"}, "id": "call-1"}
                    ],
                )
            ]
        }

    builder = StateGraph(AgentGraphState)
    builder.add_node("agent", agent)
    builder.add_node(tool.name, UiPathToolNode(tool, awrapper=tool.awrapper))  # type: ignore[attr-defined]
    builder.add_edge(START, "agent")
    builder.add_edge("agent", tool.name)
    builder.add_edge(tool.name, END)
    return builder


async def run(runtime: UiPathLangGraphRuntime, input: Any, resume: bool) -> list[Any]:
    return [
        event
        async for event in runtime.stream(
            input, options=UiPathStreamOptions(resume=resume)
        )
    ]


def final_result(events: list[Any]) -> UiPathRuntimeResult:
    result = events[-1]
    assert isinstance(result, UiPathRuntimeResult)
    return result


def only_interrupt_id(result: UiPathRuntimeResult) -> str:
    assert result.status == UiPathRuntimeStatus.SUSPENDED
    assert isinstance(result.output, dict) and len(result.output) == 1
    return next(iter(result.output))


def mock_uipath_client() -> MagicMock:
    client = MagicMock()
    client.processes.invoke_async = AsyncMock(
        return_value=Job(id=1, key="job-key", folder_key="folder-key")
    )
    client.jobs.extract_output_async = AsyncMock(
        return_value='{"out_MachineName": "CLOUD-ROBOT"}'
    )
    return client


@patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
class TestServerFallbackThroughTheRuntime:
    """Real graph, real tool node, real checkpointer and storage; only Orchestrator is mocked."""

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_local_call_then_server_call(self, mock_uipath_class, caplog):
        caplog.set_level(logging.INFO, logger="uipath_langchain.agent.tools")
        client = mock_uipath_client()
        mock_uipath_class.return_value = client

        async with checkpointer() as memory:
            graph = build_graph(is_conversational=True).compile(checkpointer=memory)
            storage = SqliteResumableStorage(memory)

            def new_runtime() -> UiPathLangGraphRuntime:
                return UiPathLangGraphRuntime(
                    graph=graph, runtime_id="rt-1", entrypoint="agent", storage=storage
                )

            # 1. The agent asks for the call; it goes to the client as local call A.
            first = await run(new_runtime(), {"messages": [], **local_inputs()}, False)
            assert tool_call_events(first) == [
                ("start", "call-1"),
                ("executing", "call-1"),
            ]
            _, start_a = find_tool_call(first, "start", "call-1")
            assert start_a.is_client_side_tool is True
            assert start_a.local_execution is not None
            assert start_a.local_execution.release_key == SAVE_NOTE["releaseKey"]
            assert start_a.metadata is None
            local_interrupt = only_interrupt_id(final_result(first))
            client.processes.invoke_async.assert_not_called()

            # 2. The client ends A as unavailable. Server call B starts before anything else,
            #    then the tool starts the server job and suspends on it.
            second = await run(new_runtime(), {local_interrupt: UNAVAILABLE}, True)
            assert tool_call_events(second) == [
                ("start", "call-1_server"),
                ("executing", "call-1_server"),
            ]
            assert isinstance(second[0], UiPathRuntimeMessageEvent)
            payload_b, start_b = find_tool_call(second, "start", "call-1_server")
            assert payload_b.message_id == "msg-1"
            assert start_b.tool_name == "Save_note"
            assert start_b.input == {"in_Text": "hi"}
            assert start_b.is_client_side_tool is None
            assert start_b.metadata is None
            assert start_b.local_execution is None
            client.processes.invoke_async.assert_called_once()
            job_interrupt = only_interrupt_id(final_result(second))

            # 3. A new runtime (the job restarted) resumes with the server job. B ends with the
            #    server result; B isn't started again and A gets no end from the agent.
            third = await run(
                new_runtime(),
                {
                    job_interrupt: Job(
                        id=1, key="job-key", folder_key="folder-key", state="Successful"
                    )
                },
                True,
            )
            assert tool_call_events(third) == [("end", "call-1_server")]
            _, end_b = find_tool_call(third, "end", "call-1_server")
            assert end_b.output == {"out_MachineName": "CLOUD-ROBOT"}
            assert not end_b.is_error
            assert message_ends(third) == ["msg-1"]
            assert final_result(third).status == UiPathRuntimeStatus.SUCCESSFUL
            client.processes.invoke_async.assert_called_once()

            # The graph saw one call and one result: the LLM history is unchanged.
            state = await graph.aget_state({"configurable": {"thread_id": "rt-1"}})
            tool_messages = [
                m for m in state.values["messages"] if isinstance(m, ToolMessage)
            ]
            assert [m.tool_call_id for m in tool_messages] == ["call-1"]
            assert "CLOUD-ROBOT" in str(tool_messages[0].content)
            # The LLM gets the server result as is, like any server run.
            assert tool_messages[0].content == '{"out_MachineName": "CLOUD-ROBOT"}'

            # Resumes replay the tool; its INFO logs are written once, not on each replay.
            info = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
            assert sum("and waiting" in m for m in info) == 1
            assert sum("starting the server job" in m for m in info) == 1

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_a_local_failure_does_not_start_a_server_call(
        self, mock_uipath_class
    ):
        client = mock_uipath_client()
        mock_uipath_class.return_value = client

        async with checkpointer() as memory:
            graph = build_graph(is_conversational=True).compile(checkpointer=memory)
            storage = SqliteResumableStorage(memory)
            runtime = UiPathLangGraphRuntime(
                graph=graph, runtime_id="rt-2", entrypoint="agent", storage=storage
            )

            first = await run(runtime, {"messages": [], **local_inputs()}, False)
            local_interrupt = only_interrupt_id(final_result(first))

            second = await run(
                runtime,
                {
                    local_interrupt: {
                        "output": "Write Text File failed",
                        "is_error": True,
                        "tool_call_id": "call-1",
                    }
                },
                True,
            )

            # The client already ended A; nothing else is sent and nothing runs on the server.
            assert tool_call_events(second) == []
            assert message_ends(second) == ["msg-1"]
            assert final_result(second).status == UiPathRuntimeStatus.SUCCESSFUL
            client.processes.invoke_async.assert_not_called()
            state = await graph.aget_state({"configurable": {"thread_id": "rt-2"}})
            tool_message = state.values["messages"][-1]
            assert tool_message.status == "error"
            assert tool_message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL]

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_the_same_unavailable_resume_twice_starts_one_server_call(
        self, mock_uipath_class
    ):
        """A replayed resume (e.g. retried delivery) must not start B a second time."""
        mock_uipath_class.return_value = mock_uipath_client()

        async with checkpointer() as memory:
            graph = build_graph(is_conversational=True).compile(checkpointer=memory)
            storage = SqliteResumableStorage(memory)
            runtime = UiPathLangGraphRuntime(
                graph=graph, runtime_id="rt-3", entrypoint="agent", storage=storage
            )
            first = await run(runtime, {"messages": [], **local_inputs()}, False)
            local_interrupt = only_interrupt_id(final_result(first))
            local_robot = runtime._local_robot
            assert local_robot is not None
            get_state = lambda: runtime._get_graph_state(runtime._get_graph_config())  # noqa: E731
            starts = await local_robot._map_server_fallback_starts(
                {local_interrupt: UNAVAILABLE}, get_state
            )
            assert [s[1] for s in starts] == ["call-1_server"]
            await runtime.chat.record_server_fallback_call(starts[0][0], starts[0][1])

            again = await local_robot._map_server_fallback_starts(
                {local_interrupt: UNAVAILABLE}, get_state
            )

            assert again == []

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_autonomous_agent_is_untouched(self, mock_uipath_class):
        """Same graph built for an autonomous agent: server job only, no local robot storage."""
        client = mock_uipath_client()
        mock_uipath_class.return_value = client

        async with checkpointer() as memory:
            graph = build_graph(is_conversational=False).compile(checkpointer=memory)
            storage = SqliteResumableStorage(memory)
            runtime = UiPathLangGraphRuntime(
                graph=graph, runtime_id="rt-4", entrypoint="agent", storage=storage
            )
            assert runtime._local_robot is None

            with (
                patch.object(
                    runtime.chat,
                    "get_server_fallback_call",
                    AsyncMock(side_effect=AssertionError("no fallback lookup")),
                ),
                patch.object(
                    runtime.chat,
                    "map_server_fallback_start_events",
                    AsyncMock(side_effect=AssertionError("no fallback start")),
                ),
            ):
                first = await run(runtime, {"messages": [], **local_inputs()}, False)
                _, start = find_tool_call(first, "start", "call-1")
                assert start.is_client_side_tool is None
                assert start.metadata is None
                assert start.local_execution is None
                job_interrupt = only_interrupt_id(final_result(first))
                client.processes.invoke_async.assert_called_once()

                second = await run(
                    runtime,
                    {
                        job_interrupt: Job(
                            id=1,
                            key="job-key",
                            folder_key="folder-key",
                            state="Successful",
                        )
                    },
                    True,
                )

            assert tool_call_events(second) == [("end", "call-1")]
            assert final_result(second).status == UiPathRuntimeStatus.SUCCESSFUL

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_a_tool_with_a_chosen_entry_point_runs_on_the_server(
        self, mock_uipath_class
    ):
        """Robot.js can only start the release's default entry point, so this tool never runs locally."""
        client = mock_uipath_client()
        mock_uipath_class.return_value = client
        resource = save_note_resource()
        resource.properties.entry_point_path = "Workflows/Other.xaml"

        async with checkpointer() as memory:
            graph = build_graph(is_conversational=True, resource=resource).compile(
                checkpointer=memory
            )
            runtime = UiPathLangGraphRuntime(
                graph=graph,
                runtime_id="rt-entry-point",
                entrypoint="agent",
                storage=SqliteResumableStorage(memory),
            )
            assert runtime._local_robot is None

            # CAS listed the tool for the local robot, but the tool isn't local robot capable.
            first = await run(runtime, {"messages": [], **local_inputs()}, False)

            _, start = find_tool_call(first, "start", "call-1")
            assert start.is_client_side_tool is None
            assert start.local_execution is None
            only_interrupt_id(final_result(first))
            client.processes.invoke_async.assert_called_once()
            _, kwargs = client.processes.invoke_async.call_args
            assert kwargs["entry_point_path"] == "Workflows/Other.xaml"


def send_email_resource() -> AgentProcessToolResourceConfig:
    """A second conversational RPA process tool that CAS doesn't list for the local robot."""
    return AgentProcessToolResourceConfig(
        type=AgentToolType.PROCESS,
        name="Send email",
        description="Send an email",
        input_schema={"type": "object", "properties": {"in_To": {"type": "string"}}},
        output_schema={"type": "object", "properties": {}},
        properties=AgentProcessToolProperties(
            process_name="Send email", folder_path="Shared/Agents"
        ),
    )


def plain_tool_node(tool: Any) -> Any:
    return UiPathToolNode(tool, awrapper=tool.awrapper)


def build_multi_call_graph(
    tools: list[Any],
    tool_calls: list[dict[str, Any]],
    node_factory: Any = plain_tool_node,
) -> StateGraph[Any]:
    """The agent asks for every call in one AI message; they run one at a time, as in the
    conversational agent's router."""

    def agent(state: AgentGraphState):
        return {"messages": [AIMessage(content="", id="msg-1", tool_calls=tool_calls)]}

    def route(state: AgentGraphState) -> str:
        index = extract_current_tool_call_index(state.messages)
        if index is None:
            return END
        message = find_latest_ai_message(state.messages)
        assert message is not None
        return message.tool_calls[index]["name"]

    builder = StateGraph(AgentGraphState)
    builder.add_node("agent", agent)
    for process_tool in tools:
        builder.add_node(process_tool.name, node_factory(process_tool))
        builder.add_conditional_edges(process_tool.name, route)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route)
    return builder


def call(tool_call_id: str, name: str = "Save_note", **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args or {"in_Text": "hi"}, "id": tool_call_id}


LOCAL_RESULT = {"output": {"out_MachineName": "MY-MAC"}, "is_error": False}


def tool_messages_in(state: Any) -> list[ToolMessage]:
    return [m for m in state.values["messages"] if isinstance(m, ToolMessage)]


@patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
class TestLocalRobotEdgeCasesThroughTheRuntime:
    """Real graph, tool nodes, checkpointer and storage; only Orchestrator is mocked."""

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_a_mismatched_entry_runs_as_a_plain_server_call(
        self, mock_uipath_class
    ):
        """The mapper never marks a call client-side when the entry names another process."""
        client = mock_uipath_client()
        mock_uipath_class.return_value = client
        mismatched = {**SAVE_NOTE, "processName": "Some other process"}

        async with checkpointer() as memory:
            graph = build_graph(is_conversational=True).compile(checkpointer=memory)
            runtime = UiPathLangGraphRuntime(
                graph=graph,
                runtime_id="rt-mismatch",
                entrypoint="agent",
                storage=SqliteResumableStorage(memory),
            )

            first = await run(
                runtime,
                {
                    "messages": [],
                    UIPATH_LOCAL_ROBOT_AVAILABLE_INPUT_KEY: True,
                    UIPATH_LOCAL_ROBOT_PROCESSES_INPUT_KEY: [mismatched],
                },
                False,
            )

            assert runtime.chat.local_robot_processes == {}
            assert tool_call_events(first) == [
                ("start", "call-1"),
                ("executing", "call-1"),
            ]
            _, start = find_tool_call(first, "start", "call-1")
            assert start.is_client_side_tool is None
            assert start.local_execution is None
            client.processes.invoke_async.assert_called_once()
            job_interrupt = only_interrupt_id(final_result(first))

            second = await run(
                runtime,
                {
                    job_interrupt: Job(
                        id=1, key="job-key", folder_key="folder-key", state="Successful"
                    )
                },
                True,
            )
            assert tool_call_events(second) == [("end", "call-1")]
            assert final_result(second).status == UiPathRuntimeStatus.SUCCESSFUL

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_a_cancelled_end_with_the_unavailable_flag_is_final(
        self, mock_uipath_class
    ):
        client = mock_uipath_client()
        mock_uipath_class.return_value = client

        async with checkpointer() as memory:
            graph = build_graph(is_conversational=True).compile(checkpointer=memory)
            runtime = UiPathLangGraphRuntime(
                graph=graph,
                runtime_id="rt-cancel",
                entrypoint="agent",
                storage=SqliteResumableStorage(memory),
            )
            first = await run(runtime, {"messages": [], **local_inputs()}, False)
            local_interrupt = only_interrupt_id(final_result(first))

            second = await run(
                runtime, {local_interrupt: {**UNAVAILABLE, "cancelled": True}}, True
            )

            assert tool_call_events(second) == []
            assert final_result(second).status == UiPathRuntimeStatus.SUCCESSFUL
            client.processes.invoke_async.assert_not_called()
            state = await graph.aget_state({"configurable": {"thread_id": "rt-cancel"}})
            tool_message = tool_messages_in(state)[-1]
            assert tool_message.status == "error"
            assert "cancelled" in str(tool_message.content)
            assert tool_message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL]

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_two_local_calls_in_one_message(self, mock_uipath_class):
        """Both go to the client; the second falls back to the server on its own."""
        client = mock_uipath_client()
        mock_uipath_class.return_value = client
        tool = create_process_tool(save_note_resource(), is_conversational=True)

        async with checkpointer() as memory:
            graph = build_multi_call_graph(
                [tool], [call("call-1"), call("call-2", in_Text="bye")]
            ).compile(checkpointer=memory)
            runtime = UiPathLangGraphRuntime(
                graph=graph,
                runtime_id="rt-two-local",
                entrypoint="agent",
                storage=SqliteResumableStorage(memory),
            )

            first = await run(runtime, {"messages": [], **local_inputs()}, False)
            assert tool_call_events(first) == [
                ("start", "call-1"),
                ("start", "call-2"),
                ("executing", "call-1"),
            ]
            for call_id in ("call-1", "call-2"):
                _, start = find_tool_call(first, "start", call_id)
                assert start.is_client_side_tool is True
                assert start.local_execution is not None

            # call-1 ran locally; call-2 now goes to the client.
            second = await run(
                runtime, {only_interrupt_id(final_result(first)): LOCAL_RESULT}, True
            )
            assert tool_call_events(second) == [("executing", "call-2")]
            _, executing = find_tool_call(second, "executing", "call-2")
            assert executing.input == {"in_Text": "bye"}

            # call-2 couldn't run locally: only it gets a server call.
            third = await run(
                runtime, {only_interrupt_id(final_result(second)): UNAVAILABLE}, True
            )
            assert tool_call_events(third) == [
                ("start", "call-2_server"),
                ("executing", "call-2_server"),
            ]
            client.processes.invoke_async.assert_called_once()

            fourth = await run(
                runtime,
                {
                    only_interrupt_id(final_result(third)): Job(
                        id=1, key="job-key", folder_key="folder-key", state="Successful"
                    )
                },
                True,
            )
            assert tool_call_events(fourth) == [("end", "call-2_server")]
            assert final_result(fourth).status == UiPathRuntimeStatus.SUCCESSFUL

            state = await graph.aget_state(
                {"configurable": {"thread_id": "rt-two-local"}}
            )
            first_message, second_message = tool_messages_in(state)
            assert first_message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL]
            assert "CLOUD-ROBOT" in str(second_message.content)

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_a_local_call_and_a_plain_server_call_in_one_message(
        self, mock_uipath_class
    ):
        client = mock_uipath_client()
        mock_uipath_class.return_value = client
        save_note = create_process_tool(save_note_resource(), is_conversational=True)
        send_email = create_process_tool(send_email_resource(), is_conversational=True)

        async with checkpointer() as memory:
            graph = build_multi_call_graph(
                [save_note, send_email],
                [call("call-1"), call("call-2", "Send_email", in_To="a@b.c")],
            ).compile(checkpointer=memory)
            runtime = UiPathLangGraphRuntime(
                graph=graph,
                runtime_id="rt-mixed",
                entrypoint="agent",
                storage=SqliteResumableStorage(memory),
            )

            first = await run(runtime, {"messages": [], **local_inputs()}, False)
            # The server call is signalled with its start; the local call after it suspends.
            assert tool_call_events(first) == [
                ("start", "call-1"),
                ("start", "call-2"),
                ("executing", "call-2"),
                ("executing", "call-1"),
            ]
            _, server_start = find_tool_call(first, "start", "call-2")
            assert server_start.is_client_side_tool is None
            assert server_start.local_execution is None
            client.processes.invoke_async.assert_not_called()

            second = await run(
                runtime, {only_interrupt_id(final_result(first)): LOCAL_RESULT}, True
            )
            assert tool_call_events(second) == []
            client.processes.invoke_async.assert_called_once()
            assert client.processes.invoke_async.call_args.kwargs["name"] == (
                "Send email"
            )

            third = await run(
                runtime,
                {
                    only_interrupt_id(final_result(second)): Job(
                        id=1, key="job-key", folder_key="folder-key", state="Successful"
                    )
                },
                True,
            )
            assert tool_call_events(third) == [("end", "call-2")]
            assert message_ends(third) == ["msg-1"]
            assert final_result(third).status == UiPathRuntimeStatus.SUCCESSFUL

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_a_confirmed_local_call_is_not_signalled_by_the_runtime(
        self, mock_uipath_class
    ):
        """The chat runtime sends the one executingToolCall when the user approves; the
        LangGraph runtime must not send another when the call reaches the local robot."""
        client = mock_uipath_client()
        mock_uipath_class.return_value = client
        tool = create_process_tool(save_note_resource(), is_conversational=True)
        tool.metadata = {
            **(tool.metadata or {}),
            REQUIRE_CONVERSATIONAL_CONFIRMATION: True,
        }

        async with checkpointer() as memory:
            graph = build_multi_call_graph([tool], [call("call-1")]).compile(
                checkpointer=memory
            )
            runtime = UiPathLangGraphRuntime(
                graph=graph,
                runtime_id="rt-confirm",
                entrypoint="agent",
                storage=SqliteResumableStorage(memory),
            )

            first = await run(runtime, {"messages": [], **local_inputs()}, False)
            assert tool_call_events(first) == [("start", "call-1")]
            _, start = find_tool_call(first, "start", "call-1")
            assert start.require_confirmation is True
            assert start.is_client_side_tool is True
            assert start.local_execution is not None

            second = await run(
                runtime,
                {
                    only_interrupt_id(final_result(first)): {
                        "approved": True,
                        "input": {"in_Text": "edited"},
                    }
                },
                True,
            )
            assert tool_call_events(second) == []
            result = final_result(second)
            assert isinstance(result.output, dict)
            local_request: dict[str, Any] = result.output[only_interrupt_id(result)]
            assert local_request["input"] == {"in_Text": "edited"}
            assert (
                local_request["local_execution"]["releaseKey"]
                == (SAVE_NOTE["releaseKey"])
            )

            third = await run(runtime, {only_interrupt_id(result): LOCAL_RESULT}, True)
            assert tool_call_events(third) == []
            assert final_result(third).status == UiPathRuntimeStatus.SUCCESSFUL
            client.processes.invoke_async.assert_not_called()

    @pytest.mark.asyncio
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_a_guardrail_wrapped_local_call(self, mock_uipath_class, monkeypatch):
        """A tool guardrail subgraph around the process tool: the runtime still finds the
        tool, the call goes to the client after the pre-execution guardrail passes."""
        client = mock_uipath_client()
        mock_uipath_class.return_value = client
        fake = _patch_uipath(monkeypatch, result=GuardrailValidationResultType.PASSED)
        guardrail = BuiltInValidatorGuardrail.model_validate(
            {
                "$guardrailType": "builtInValidator",
                "id": "judge",
                "name": "Judge",
                "description": "Checks the tool's input and output.",
                "enabledForEvals": True,
                "selector": {"scopes": ["Tool"], "matchNames": ["Save_note"]},
                "validatorType": "llm_as_judge",
                "validatorParameters": [
                    {"$parameterType": "enum", "id": "detectionScope", "value": "Both"}
                ],
            }
        )

        def guarded_node(tool: Any) -> Any:
            subgraph = create_tool_guardrails_subgraph(
                (tool.name, plain_tool_node(tool)),
                [(guardrail, BlockAction("blocked"))],
            )
            return wrap_tools_with_error_handling({tool.name: subgraph})[tool.name]

        tool = create_process_tool(save_note_resource(), is_conversational=True)
        async with checkpointer() as memory:
            graph = build_multi_call_graph(
                [tool], [call("call-1")], node_factory=guarded_node
            ).compile(checkpointer=memory)
            runtime = UiPathLangGraphRuntime(
                graph=graph,
                runtime_id="rt-guarded",
                entrypoint="agent",
                storage=SqliteResumableStorage(memory),
            )
            assert runtime._local_robot is not None
            assert list(runtime._local_robot.tools) == ["Save_note"]

            first = await run(runtime, {"messages": [], **local_inputs()}, False)
            assert tool_call_events(first) == [
                ("start", "call-1"),
                ("executing", "call-1"),
            ]
            _, start = find_tool_call(first, "start", "call-1")
            assert start.is_client_side_tool is True
            assert start.local_execution is not None
            assert (
                fake.guardrails.call_count == 1
            )  # pre-execution, before the client runs it

            second = await run(
                runtime, {only_interrupt_id(final_result(first)): LOCAL_RESULT}, True
            )
            assert tool_call_events(second) == []
            assert final_result(second).status == UiPathRuntimeStatus.SUCCESSFUL
            client.processes.invoke_async.assert_not_called()
            state = await graph.aget_state(
                {"configurable": {"thread_id": "rt-guarded"}}
            )
            tool_message = tool_messages_in(state)[-1]
            assert tool_message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL]
            assert "MY-MAC" in str(tool_message.content)


def build_coded_agent_graph() -> StateGraph[Any]:
    """A plain coded LangGraph agent: an ordinary tool that pauses for input, no local robot tools."""

    @tool
    def ask_user(question: str) -> str:
        """Ask the user a question."""
        return str(interrupt({"question": question}))

    def agent(state: MessagesState):
        return {
            "messages": [
                AIMessage(
                    content="",
                    id="msg-1",
                    tool_calls=[
                        {
                            "name": "ask_user",
                            "args": {"question": "ok?"},
                            "id": "call-1",
                        }
                    ],
                )
            ]
        }

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode([ask_user]))
    builder.add_edge(START, "agent")
    builder.add_edge("agent", "tools")
    builder.add_edge("tools", END)
    return builder


class TestCodedAgentIsolation:
    """A coded agent's tools never get local robot handling, whatever the resume value holds."""

    @pytest.mark.asyncio
    async def test_the_flag_in_a_resume_value_does_nothing(self):
        async with checkpointer() as memory:
            graph = build_coded_agent_graph().compile(checkpointer=memory)
            storage = SqliteResumableStorage(memory)
            runtime = UiPathLangGraphRuntime(
                graph=graph, runtime_id="rt-coded", entrypoint="agent", storage=storage
            )
            assert runtime._local_robot is None

            with (
                patch.object(
                    runtime.chat,
                    "get_server_fallback_call",
                    AsyncMock(side_effect=AssertionError("no fallback lookup")),
                ),
                patch.object(
                    runtime.chat,
                    "map_server_fallback_start_events",
                    AsyncMock(side_effect=AssertionError("no fallback start")),
                ),
                patch.object(
                    ConversationalLocalRobot,
                    "prepare",
                    AsyncMock(side_effect=AssertionError("no local robot handling")),
                ),
            ):
                first = await run(runtime, {"messages": [], **local_inputs()}, False)
                _, start = find_tool_call(first, "start", "call-1")
                assert start.is_client_side_tool is None
                assert start.local_execution is None
                interrupt_id = only_interrupt_id(final_result(first))

                second = await run(
                    runtime,
                    {
                        interrupt_id: {
                            "output": {
                                "code": "LocalRobotUnavailable",
                                "reason": "robot-unavailable",
                            },
                            "is_error": True,
                            "local_execution_unavailable": True,
                        }
                    },
                    True,
                )

            events = tool_call_events(second)
            assert events == [("end", "call-1")]
            assert not any(
                call_id.endswith(SERVER_FALLBACK_TOOL_CALL_SUFFIX)
                for _, call_id in events
            )
            assert final_result(second).status == UiPathRuntimeStatus.SUCCESSFUL
            state = await graph.aget_state({"configurable": {"thread_id": "rt-coded"}})
            tool_message = state.values["messages"][-1]
            assert isinstance(tool_message, ToolMessage)


def test_server_call_id_shape():
    assert server_fallback_tool_call_id("toolu_01ABC") == "toolu_01ABC_server"
