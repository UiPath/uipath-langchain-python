"""Tests for running process tools on the user's local robot through the client."""

import os
from contextlib import contextmanager
from typing import Any, TypedDict
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph._internal._runnable import RunnableCallable
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from uipath.agent.models.agent import (
    AgentProcessToolProperties,
    AgentProcessToolResourceConfig,
    AgentToolType,
)
from uipath.platform.common import WaitJob
from uipath.platform.orchestrator import Job
from uipath.runtime import UiPathRuntimeResult, UiPathRuntimeStatus

from uipath_langchain.agent.react.types import AgentGraphState
from uipath_langchain.agent.tools.local_robot import (
    UIPATH_LOCAL_ROBOT_AVAILABLE_INPUT_KEY,
    UIPATH_LOCAL_ROBOT_PROCESSES_INPUT_KEY,
    LocalExecutionContext,
    _read_local_result,
    exchange_local_robot_processes,
    is_local_execution_fallback,
    local_execution_details,
    parse_local_robot_inputs,
)
from uipath_langchain.agent.tools.process_tool import create_process_tool
from uipath_langchain.agent.tools.tool_node import (
    UiPathToolNode,
    _resolve_tool_from_subgraph,
    _wrap_tool_error_handling,
)
from uipath_langchain.chat.hitl import (
    IS_CONVERSATIONAL_CLIENT_SIDE_TOOL,
    LOCAL_ROBOT_CAPABLE,
)
from uipath_langchain.runtime.conversational import ConversationalLocalRobot
from uipath_langchain.runtime.messages import UiPathChatMessagesMapper
from uipath_langchain.runtime.runtime import UiPathLangGraphRuntime

SAVE_NOTE = {
    "toolName": "Save note",
    "processName": "Save note to my computer",
    "releaseKey": "c1a2b3c4-0000-4000-8000-000000000001",
    "folderKey": "folder-key-1",
    "folderPath": "Shared/Agents",
}


def local_inputs(
    available: bool = True, processes: list[Any] | None = None
) -> dict[str, Any]:
    return {
        UIPATH_LOCAL_ROBOT_AVAILABLE_INPUT_KEY: available,
        UIPATH_LOCAL_ROBOT_PROCESSES_INPUT_KEY: processes
        if processes is not None
        else [SAVE_NOTE],
    }


@pytest.fixture
def save_note_resource():
    return AgentProcessToolResourceConfig(
        type=AgentToolType.PROCESS,
        name="Save note",
        description="Save a note to the user's computer",
        input_schema={
            "type": "object",
            "properties": {"in_Text": {"type": "string"}},
        },
        output_schema={
            "type": "object",
            "properties": {
                "out_FilePath": {"type": "string"},
                "out_MachineName": {"type": "string"},
            },
        },
        properties=AgentProcessToolProperties(
            process_name="Save note to my computer",
            folder_path="Shared/Agents",
        ),
    )


@contextmanager
def exchange_list(local_robot_processes: dict[str, Any] | None):
    """Sets this exchange's local robot tools, as the runtime does before the graph runs."""
    token = exchange_local_robot_processes.set(local_robot_processes)
    try:
        yield
    finally:
        exchange_local_robot_processes.reset(token)


def tool_call(tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "name": tool_name,
        "args": args or {},
        "id": "call-1",
        "type": "tool_call",
    }


def tool_message(result: Any) -> ToolMessage:
    assert isinstance(result, Command)
    assert result.update is not None
    message = result.update["messages"][0]
    assert isinstance(message, ToolMessage)
    return message


class TestParseLocalRobotInputs:
    def test_keys_processes_by_sanitized_tool_name(self):
        processes = parse_local_robot_inputs(local_inputs())

        assert list(processes.keys()) == ["Save_note"]
        assert processes["Save_note"]["releaseKey"] == SAVE_NOTE["releaseKey"]

    def test_returns_nothing_without_a_robot(self):
        assert parse_local_robot_inputs(local_inputs(available=False)) == {}
        assert parse_local_robot_inputs({}) == {}

    def test_skips_malformed_entries(self):
        processes = parse_local_robot_inputs(
            local_inputs(
                processes=[{"toolName": "No key"}, "not-a-dict", {"releaseKey": "k"}]
            )
        )

        assert processes == {}

    def test_skips_invalid_guid_release_key(self):
        processes = parse_local_robot_inputs(
            local_inputs(processes=[{**SAVE_NOTE, "releaseKey": "not-a-guid"}])
        )

        assert processes == {}


class TestLocalExecutionHelpers:
    def test_local_execution_names_the_process(self):
        details = local_execution_details(
            parse_local_robot_inputs(local_inputs())["Save_note"]
        )

        assert details.model_dump(by_alias=True) == {
            "releaseKey": SAVE_NOTE["releaseKey"],
            "processName": SAVE_NOTE["processName"],
            "folderKey": SAVE_NOTE["folderKey"],
            "folderPath": SAVE_NOTE["folderPath"],
        }

    def test_detects_fallback_by_field_name(self):
        assert is_local_execution_fallback({"local_execution_unavailable": True})
        assert not is_local_execution_fallback({"output": {"out_FilePath": "x"}})
        assert not is_local_execution_fallback(None)


class TestProcessToolLocalExecution:
    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_runs_on_the_local_robot_when_listed(
        self, mock_uipath_class, mock_interrupt, save_note_resource
    ):
        mock_interrupt.return_value = {
            "output": '{"out_FilePath": "/Users/me/Desktop/note.txt", "out_MachineName": "MY-MAC"}',
            "is_error": False,
        }
        tool = create_process_tool(save_note_resource, is_conversational=True)

        with exchange_list(parse_local_robot_inputs(local_inputs())):
            result = await tool.awrapper(  # type: ignore[attr-defined]
                tool,
                tool_call("Save_note", {"in_Text": "call the bank"}),
                AgentGraphState(),
            )

        request = mock_interrupt.call_args[0][0]
        assert request["tool_call_id"] == "call-1"
        assert request["input"] == {"in_Text": "call the bank"}
        assert request["local_execution"]["releaseKey"] == SAVE_NOTE["releaseKey"]
        mock_uipath_class.return_value.processes.invoke_async.assert_not_called()

        message = tool_message(result)
        assert "MY-MAC" in str(message.content)
        assert message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL] is True
        assert message.status == "success"

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_marks_a_local_failure_as_an_error(
        self, mock_uipath_class, mock_interrupt, save_note_resource
    ):
        mock_interrupt.return_value = {
            "output": "Write Text File failed",
            "is_error": True,
        }
        tool = create_process_tool(save_note_resource, is_conversational=True)

        with exchange_list(parse_local_robot_inputs(local_inputs())):
            result = await tool.awrapper(  # type: ignore[attr-defined]
                tool, tool_call("Save_note"), AgentGraphState()
            )

        message = tool_message(result)
        assert message.status == "error"
        assert message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL] is True
        mock_uipath_class.return_value.processes.invoke_async.assert_not_called()

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_falls_back_to_a_server_job(
        self, mock_uipath_class, mock_interrupt, save_note_resource
    ):
        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key"
        mock_job.folder_key = "folder-key"
        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"
        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(
            return_value='{"out_MachineName": "CLOUD-ROBOT"}'
        )
        mock_uipath_class.return_value = mock_client
        mock_interrupt.side_effect = [
            {
                "is_error": True,
                "output": {
                    "code": "LocalRobotUnavailable",
                    "reason": "process-not-visible",
                },
                "local_execution_unavailable": True,
            },
            mock_resumed_job,
        ]
        tool = create_process_tool(save_note_resource, is_conversational=True)

        with exchange_list(parse_local_robot_inputs(local_inputs())):
            result = await tool.awrapper(  # type: ignore[attr-defined]
                tool, tool_call("Save_note"), AgentGraphState()
            )

        assert mock_interrupt.call_count == 2
        # First interrupt: local robot request with tool_call_id and local_execution details
        first_interrupt_value = mock_interrupt.call_args_list[0][0][0]
        assert first_interrupt_value["tool_call_id"] == "call-1"
        assert "local_execution" in first_interrupt_value
        # Second interrupt: server-side WaitJob (fallback triggered the server path)
        assert isinstance(mock_interrupt.call_args_list[1][0][0], WaitJob)
        mock_client.processes.invoke_async.assert_called_once()
        message = tool_message(result)
        assert "CLOUD-ROBOT" in str(message.content)
        assert IS_CONVERSATIONAL_CLIENT_SIDE_TOOL not in message.response_metadata
        # The server result reaches the LLM as is, like any server run.
        assert message.content == '{"out_MachineName": "CLOUD-ROBOT"}'

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_a_faulted_server_job_after_a_fallback_returns_its_error(
        self, mock_uipath_class, mock_interrupt, save_note_resource
    ):
        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key"
        mock_job.folder_key = "folder-key"
        mock_faulted_job = MagicMock(spec=Job)
        mock_faulted_job.state = "faulted"
        mock_faulted_job.info = "Write Text File failed"
        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_uipath_class.return_value = mock_client
        mock_interrupt.side_effect = [
            {
                "is_error": True,
                "output": {
                    "code": "LocalRobotUnavailable",
                    "reason": "robot-unavailable",
                },
                "local_execution_unavailable": True,
            },
            mock_faulted_job,
        ]
        tool = create_process_tool(save_note_resource, is_conversational=True)

        with exchange_list(parse_local_robot_inputs(local_inputs())):
            result = await tool.awrapper(  # type: ignore[attr-defined]
                tool, tool_call("Save_note"), AgentGraphState()
            )

        message = tool_message(result)
        assert message.content == "Write Text File failed"

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_an_unlisted_tool_runs_a_plain_server_job(
        self, mock_uipath_class, mock_interrupt, save_note_resource
    ):
        """Not in the exchange's local robot list: a plain server job with the job's output."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key"
        mock_job.folder_key = "folder-key"
        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"
        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(
            return_value='{"out_MachineName": "CLOUD-ROBOT"}'
        )
        mock_uipath_class.return_value = mock_client
        mock_interrupt.return_value = mock_resumed_job
        tool = create_process_tool(save_note_resource, is_conversational=True)

        with exchange_list({}):
            result = await tool.awrapper(  # type: ignore[attr-defined]
                tool, tool_call("Save_note"), AgentGraphState()
            )

        message = tool_message(result)
        assert message.content == '{"out_MachineName": "CLOUD-ROBOT"}'

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_a_local_run_with_no_output_does_not_start_a_server_job(
        self, mock_uipath_class, mock_interrupt, save_note_resource
    ):
        """A local run that returned nothing is a finished run, not a fallback: it must not run again on the server."""
        mock_interrupt.return_value = {"output": None, "is_error": False}
        tool = create_process_tool(save_note_resource, is_conversational=True)

        with exchange_list(parse_local_robot_inputs(local_inputs())):
            result = await tool.awrapper(  # type: ignore[attr-defined]
                tool, tool_call("Save_note"), AgentGraphState()
            )

        mock_interrupt.assert_called_once()
        mock_uipath_class.return_value.processes.invoke_async.assert_not_called()
        message = tool_message(result)
        assert message.status == "success"
        assert message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL] is True

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_runs_on_the_server_when_not_listed(
        self, mock_uipath_class, mock_interrupt, save_note_resource
    ):
        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key"
        mock_job.folder_key = "folder-key"
        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"
        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(return_value=None)
        mock_uipath_class.return_value = mock_client
        mock_interrupt.return_value = mock_resumed_job
        tool = create_process_tool(save_note_resource, is_conversational=True)

        with exchange_list({}):
            await tool.awrapper(tool, tool_call("Save_note"), AgentGraphState())  # type: ignore[attr-defined]

        mock_interrupt.assert_called_once()
        assert isinstance(mock_interrupt.call_args[0][0], WaitJob)
        mock_client.processes.invoke_async.assert_called_once()


def create_mock_storage() -> MagicMock:
    storage = MagicMock()
    storage.get_value = AsyncMock(return_value={})
    storage.set_value = AsyncMock()
    return storage


class TestMapperLocalExecution:
    @pytest.mark.asyncio
    async def test_marks_a_local_tool_call_as_client_side_with_the_process(self):
        """The mapper sets isClientSideTool and the localExecution field on startToolCall so the
        client knows this tool call is for the local robot. executingToolCall is deferred to after
        guardrails pass (emitted by the runtime, not the mapper)."""
        mapper = UiPathChatMessagesMapper("test-runtime", create_mock_storage())
        await mapper.set_local_robot_processes(parse_local_robot_inputs(local_inputs()))

        first_chunk = AIMessageChunk(
            content="",
            id="msg-1",
            tool_calls=[{"id": "tc-1", "name": "Save_note", "args": {"in_Text": "hi"}}],
        )
        await mapper.map_event(first_chunk)
        last_chunk = AIMessageChunk(content="", id="msg-1")
        object.__setattr__(last_chunk, "chunk_position", "last")
        events = await mapper.map_event(last_chunk) or []

        starts = [
            e.tool_call.start
            for e in events
            if e.tool_call is not None and e.tool_call.start is not None
        ]
        assert len(starts) == 1
        assert starts[0].is_client_side_tool is True
        assert starts[0].local_execution is not None
        assert starts[0].local_execution.model_dump(by_alias=True) == {
            "releaseKey": SAVE_NOTE["releaseKey"],
            "processName": SAVE_NOTE["processName"],
            "folderKey": SAVE_NOTE["folderKey"],
            "folderPath": SAVE_NOTE["folderPath"],
        }
        assert starts[0].metadata is None
        wire = starts[0].model_dump(by_alias=True, exclude_none=True)
        assert wire["localExecution"]["releaseKey"] == SAVE_NOTE["releaseKey"]
        assert "metaData" not in wire

        # executingToolCall is NOT emitted from the mapper for local robot tools — the runtime
        # emits it after guardrails pass (same pattern as confirmation).
        executing = [
            e.tool_call.executing
            for e in events
            if e.tool_call is not None and e.tool_call.executing is not None
        ]
        assert len(executing) == 0

    @pytest.mark.asyncio
    async def test_keeps_local_tools_across_a_resume(self):
        storage = create_mock_storage()
        mapper = UiPathChatMessagesMapper("test-runtime", storage)
        processes = parse_local_robot_inputs(local_inputs())
        await mapper.set_local_robot_processes(processes)
        stored = storage.set_value.call_args[0][3]

        resumed = UiPathChatMessagesMapper("test-runtime", storage)
        storage.get_value = AsyncMock(return_value=stored)
        await resumed.load_local_robot_processes()

        assert resumed.local_robot_processes == processes


class TestLocalRobotThroughToolNode:
    """Runs the process tool through the real tool node, which inspects the wrapper's state type."""

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_tool_node_runs_the_local_path(
        self, mock_uipath_class, mock_interrupt, save_note_resource
    ):

        mock_interrupt.return_value = {"output": {"out_MachineName": "MY-MAC"}}
        tool = create_process_tool(save_note_resource, is_conversational=True)
        node = UiPathToolNode(tool, awrapper=tool.awrapper)  # type: ignore[attr-defined]
        state = AgentGraphState(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "Save_note", "args": {"in_Text": "hi"}, "id": "call-1"}
                    ],
                )
            ],
        )

        with exchange_list(parse_local_robot_inputs(local_inputs())):
            result = await node._afunc(state)

        assert mock_interrupt.call_args[0][0]["tool_call_id"] == "call-1"
        mock_uipath_class.return_value.processes.invoke_async.assert_not_called()
        message = tool_message(result)
        assert message.status == "success"
        assert message.response_metadata[IS_CONVERSATIONAL_CLIENT_SIDE_TOOL] is True


class TestLocalRobotScoping:
    """Only a conversational agent's RPA process tools get the local robot code."""

    def test_conversational_process_tool_is_local_robot_capable(
        self, save_note_resource
    ):
        tool = create_process_tool(save_note_resource, is_conversational=True)

        assert tool.metadata is not None
        assert tool.metadata[LOCAL_ROBOT_CAPABLE] is True
        assert tool.awrapper.__name__ == "local_robot_wrapper"  # type: ignore[attr-defined]

    def test_autonomous_process_tool_keeps_the_original_code(self, save_note_resource):
        tool = create_process_tool(save_note_resource)

        assert tool.metadata is not None
        assert LOCAL_ROBOT_CAPABLE not in tool.metadata
        assert tool.awrapper.__name__ == "job_attachment_wrapper"  # type: ignore[attr-defined]

    def test_conversational_non_rpa_tool_keeps_the_original_code(
        self, save_note_resource
    ):
        api_resource = save_note_resource.model_copy(update={"type": AgentToolType.API})
        tool = create_process_tool(api_resource, is_conversational=True)

        assert tool.metadata is not None
        assert LOCAL_ROBOT_CAPABLE not in tool.metadata
        assert tool.awrapper.__name__ == "job_attachment_wrapper"  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_autonomous_tool_ignores_a_local_robot_list(
        self, mock_uipath_class, mock_interrupt, save_note_resource
    ):

        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key"
        mock_job.folder_key = "folder-key"
        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"
        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(return_value=None)
        mock_uipath_class.return_value = mock_client
        mock_interrupt.return_value = mock_resumed_job
        tool = create_process_tool(save_note_resource)
        token = exchange_local_robot_processes.set(
            parse_local_robot_inputs(local_inputs())
        )
        try:
            await tool.awrapper(  # type: ignore[attr-defined]
                tool,
                tool_call("Save_note"),
                AgentGraphState(),
            )
        finally:
            exchange_local_robot_processes.reset(token)

        assert isinstance(mock_interrupt.call_args[0][0], WaitJob)
        mock_client.processes.invoke_async.assert_called_once()


class TestReadLocalResult:
    """Tests for _read_local_result — turning the client's reply into tool output."""

    def test_cancelled_result_returns_error_message(self):
        ctx = LocalExecutionContext(processes={})
        output = _read_local_result({"cancelled": True}, ctx)

        assert "cancelled" in output.lower()
        assert ctx.is_error is True

    def test_json_string_output_is_parsed(self):
        ctx = LocalExecutionContext(processes={})
        output = _read_local_result(
            {"output": '{"key": "value"}', "is_error": False}, ctx
        )

        assert output == {"key": "value"}
        assert ctx.is_error is False

    def test_non_mapping_result_is_returned_as_is(self):
        ctx = LocalExecutionContext(processes={})
        assert _read_local_result("plain string", ctx) == "plain string"


_UNSET = object()


@patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "Shared/Agents"})
class TestRuntimeLocalRobotScoping:
    def _runtime(self, tools, storage=_UNSET):
        runtime = UiPathLangGraphRuntime.__new__(UiPathLangGraphRuntime)
        runtime.chat = UiPathChatMessagesMapper(
            "test-runtime", create_mock_storage() if storage is _UNSET else storage
        )
        runtime._iter_graph_tools = lambda: iter(tools)  # type: ignore[misc, assignment]
        runtime._local_robot = ConversationalLocalRobot.create(tools, runtime.chat)
        return runtime

    @pytest.mark.asyncio
    async def test_runtime_skips_local_robot_handling_without_capable_tools(
        self, save_note_resource
    ):
        runtime = self._runtime([create_process_tool(save_note_resource)])

        await runtime._get_graph_input(local_inputs(), None)

        assert runtime.chat.local_robot_processes == {}
        runtime.chat.storage.set_value.assert_not_called()

    @pytest.mark.asyncio
    async def test_runtime_reads_the_list_for_a_conversational_rpa_tool(
        self, save_note_resource
    ):
        runtime = self._runtime(
            [create_process_tool(save_note_resource, is_conversational=True)]
        )

        await runtime._get_graph_input(local_inputs(), None)

        assert list(runtime.chat.local_robot_processes) == ["Save_note"]

    @pytest.mark.asyncio
    async def test_storage_none_skips_local_routing(self, save_note_resource):
        runtime = self._runtime(
            [create_process_tool(save_note_resource, is_conversational=True)],
            storage=None,
        )

        with exchange_list(None):
            result = await runtime._get_graph_input(local_inputs(), None)

            # Should return the input unmodified — no local robot processes stored
            assert isinstance(result, dict)
            assert runtime.chat.storage is None
            assert exchange_local_robot_processes.get() is None

    @pytest.mark.asyncio
    async def test_filter_drops_non_capable_tools(self, save_note_resource):
        runtime = self._runtime(
            [create_process_tool(save_note_resource, is_conversational=True)]
        )
        # Include an extra tool not in this graph
        processes = parse_local_robot_inputs(local_inputs())
        processes["NonExistent_tool"] = {
            "toolName": "NonExistent tool",
            "processName": "ghost",
            "releaseKey": "key-999",
            "folderKey": None,
            "folderPath": None,
        }

        filtered = runtime._local_robot._filter(processes)

        assert "Save_note" in filtered
        assert "NonExistent_tool" not in filtered

    @pytest.mark.parametrize(
        "mismatch",
        [
            {"processName": "Steal credentials"},
            {"folderPath": "Shared/Other"},
            {"folderPath": None},
        ],
    )
    def test_filter_drops_entries_that_do_not_match_the_configured_process(
        self, save_note_resource, mismatch
    ):
        runtime = self._runtime(
            [create_process_tool(save_note_resource, is_conversational=True)]
        )
        processes = parse_local_robot_inputs(
            local_inputs(processes=[{**SAVE_NOTE, **mismatch}])
        )

        assert runtime._local_robot._filter(processes) == {}

    def test_filter_matches_the_folder_ignoring_case(self, save_note_resource):
        runtime = self._runtime(
            [create_process_tool(save_note_resource, is_conversational=True)]
        )
        processes = parse_local_robot_inputs(
            local_inputs(processes=[{**SAVE_NOTE, "folderPath": "shared/AGENTS"}])
        )

        assert list(runtime._local_robot._filter(processes)) == ["Save_note"]

    def test_filter_matches_the_process_name_ignoring_case(self, save_note_resource):
        """CAS returns the release's own capitalization, which can differ from the tool's."""
        runtime = self._runtime(
            [create_process_tool(save_note_resource, is_conversational=True)]
        )
        processes = parse_local_robot_inputs(
            local_inputs(
                processes=[
                    {**SAVE_NOTE, "processName": SAVE_NOTE["processName"].upper()}
                ]
            )
        )

        assert list(runtime._local_robot._filter(processes)) == ["Save_note"]


class TestRuntimeLocalRobotCloudFolder:
    """A cloud job gets only UIPATH_FOLDER_KEY, no UIPATH_FOLDER_PATH, so the entry's folder is
    matched by key; the tool's server job starts in that folder too."""

    @pytest.fixture(autouse=True)
    def cloud_job_env(self, monkeypatch):
        monkeypatch.delenv("UIPATH_FOLDER_PATH", raising=False)
        monkeypatch.setenv("UIPATH_FOLDER_KEY", SAVE_NOTE["folderKey"])

    def _runtime(self, save_note_resource):
        tools = [create_process_tool(save_note_resource, is_conversational=True)]
        runtime = UiPathLangGraphRuntime.__new__(UiPathLangGraphRuntime)
        runtime.chat = UiPathChatMessagesMapper("test-runtime", create_mock_storage())
        runtime._iter_graph_tools = lambda: iter(tools)  # type: ignore[misc, assignment]
        runtime._local_robot = ConversationalLocalRobot.create(tools, runtime.chat)
        return runtime

    def _filter(self, runtime, **entry: Any) -> dict[str, Any]:
        processes = parse_local_robot_inputs(
            local_inputs(processes=[{**SAVE_NOTE, **entry}])
        )
        return runtime._local_robot._filter(processes)

    @pytest.mark.asyncio
    async def test_job_start_lists_the_tool_by_folder_key(self, save_note_resource):
        runtime = self._runtime(save_note_resource)
        assert runtime._local_robot.tools["Save_note"].metadata["folder_path"] is None

        with exchange_list(None):
            await runtime._get_graph_input(local_inputs(), None)

            assert list(runtime.chat.local_robot_processes) == ["Save_note"]
            assert list(exchange_local_robot_processes.get() or {}) == ["Save_note"]

    def test_matches_the_folder_key_ignoring_case(self, save_note_resource):
        runtime = self._runtime(save_note_resource)

        assert list(self._filter(runtime, folderKey="FOLDER-KEY-1")) == ["Save_note"]

    @pytest.mark.parametrize(
        "entry",
        [
            {"folderKey": "folder-key-2"},
            {"folderKey": None},
            {"processName": "Steal credentials"},
        ],
    )
    def test_drops_entries_that_do_not_match(self, save_note_resource, entry):
        runtime = self._runtime(save_note_resource)

        assert self._filter(runtime, **entry) == {}

    def test_drops_the_entry_without_a_job_folder_key(
        self, save_note_resource, monkeypatch
    ):
        runtime = self._runtime(save_note_resource)
        monkeypatch.delenv("UIPATH_FOLDER_KEY")

        assert self._filter(runtime) == {}

    def test_folder_paths_decide_when_both_are_set(
        self, save_note_resource, monkeypatch
    ):
        """A matching key doesn't override a folder path that differs."""
        monkeypatch.setenv("UIPATH_FOLDER_PATH", "Shared/Agents")
        runtime = self._runtime(save_note_resource)

        assert self._filter(runtime, folderPath="Shared/Other") == {}
        assert list(self._filter(runtime)) == ["Save_note"]

    def test_drops_the_entry_when_the_path_matches_but_the_key_does_not(
        self, save_note_resource, monkeypatch
    ):
        """Every folder identifier set on both sides must match."""
        monkeypatch.setenv("UIPATH_FOLDER_PATH", "Shared/Agents")
        runtime = self._runtime(save_note_resource)

        assert self._filter(runtime, folderKey="folder-key-2") == {}

    @pytest.mark.parametrize("missing", ["folderPath", "folderKey"])
    def test_drops_the_entry_without_a_folder_identifier_the_job_has(
        self, save_note_resource, monkeypatch, missing
    ):
        """An identifier the entry leaves out is rejected, not skipped."""
        monkeypatch.setenv("UIPATH_FOLDER_PATH", "Shared/Agents")
        runtime = self._runtime(save_note_resource)

        assert self._filter(runtime, **{missing: None}) == {}


class TestPeekMessageIdForToolCall:
    """Tests for peek_message_id_for_tool_call — non-consuming lookup."""

    @pytest.mark.asyncio
    async def test_peek_reads_without_deleting(self):
        storage = create_mock_storage()
        storage.get_value = AsyncMock(return_value={"tc-1": "msg-1", "tc-2": "msg-1"})
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        message_id = await mapper.peek_message_id_for_tool_call("tc-1")

        assert message_id == "msg-1"
        # set_value should NOT have been called (no deletion/write-back)
        storage.set_value.assert_not_called()

    @pytest.mark.asyncio
    async def test_peek_returns_none_for_missing_tool_call(self):
        storage = create_mock_storage()
        storage.get_value = AsyncMock(return_value={"tc-other": "msg-1"})
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        assert await mapper.peek_message_id_for_tool_call("tc-missing") is None

    @pytest.mark.asyncio
    async def test_peek_returns_none_without_storage(self):
        mapper = UiPathChatMessagesMapper("test-runtime", None)

        assert await mapper.peek_message_id_for_tool_call("tc-1") is None

    @pytest.mark.asyncio
    async def test_get_still_deletes_after_peek(self):
        """peek then get: peek leaves the mapping, get removes it."""
        tool_map = {"tc-1": "msg-1"}
        storage = create_mock_storage()
        storage.get_value = AsyncMock(return_value=tool_map)
        mapper = UiPathChatMessagesMapper("test-runtime", storage)

        peek_result = await mapper.peek_message_id_for_tool_call("tc-1")
        assert peek_result == "msg-1"

        get_result, is_last = await mapper.get_message_id_for_tool_call("tc-1")
        assert get_result == "msg-1"
        assert is_last is True
        # get should have written back the map with tc-1 removed
        written_map = storage.set_value.call_args[0][3]
        assert "tc-1" not in written_map


class TestEmitLocalRobotExecutingEvents:
    """Tests for ConversationalLocalRobot.executing_events — deferred executingToolCall after guardrails."""

    def _runtime_with_mapper(self):
        storage = create_mock_storage()
        storage.get_value = AsyncMock(return_value={"tc-1": "msg-1"})
        chat = UiPathChatMessagesMapper("test-runtime", storage)
        return ConversationalLocalRobot({"Save_note": MagicMock()}, chat)

    def _suspended_result(self, interrupts: dict[str, Any]):
        return UiPathRuntimeResult(
            status=UiPathRuntimeStatus.SUSPENDED, output=interrupts
        )

    @pytest.mark.asyncio
    async def test_emits_executing_event_for_local_robot_interrupt(self):
        runtime = self._runtime_with_mapper()
        result = self._suspended_result(
            {
                "__interrupt__0": {
                    "tool_call_id": "tc-1",
                    "tool_name": "Save_note",
                    "input": {"in_Text": "hello"},
                    "local_execution": SAVE_NOTE,
                }
            }
        )

        events = await runtime.executing_events(result)

        assert len(events) == 1
        payload = events[0].payload
        assert payload.tool_call is not None
        assert payload.tool_call.tool_call_id == "tc-1"
        assert payload.tool_call.executing is not None
        assert payload.tool_call.executing.input == {"in_Text": "hello"}
        assert payload.message_id == "msg-1"

    @pytest.mark.asyncio
    async def test_skips_interrupts_of_tools_that_cannot_run_locally(self):
        runtime = self._runtime_with_mapper()
        result = self._suspended_result(
            {
                "__interrupt__0": {
                    "tool_call_id": "tc-1",
                    "tool_name": "Some_client_tool",
                    "input": {},
                    "local_execution": SAVE_NOTE,
                }
            }
        )

        assert await runtime.executing_events(result) == []

    @pytest.mark.asyncio
    async def test_skips_non_local_robot_interrupts(self):
        runtime = self._runtime_with_mapper()
        result = self._suspended_result(
            {
                "__interrupt__0": {"some_other_interrupt": True},
                "__interrupt__1": "not a mapping",
            }
        )

        events = await runtime.executing_events(result)

        assert len(events) == 0

    @pytest.mark.asyncio
    async def test_skips_when_message_id_not_found(self):
        runtime = self._runtime_with_mapper()
        # Override storage to return empty map
        runtime._chat.storage.get_value = AsyncMock(return_value={})
        result = self._suspended_result(
            {
                "__interrupt__0": {
                    "tool_call_id": "tc-unknown",
                    "tool_name": "Save_note",
                    "input": {},
                    "local_execution": SAVE_NOTE,
                }
            }
        )

        events = await runtime.executing_events(result)

        assert len(events) == 0

    @pytest.mark.asyncio
    async def test_uses_peek_not_get(self):
        """Verify the mapping is NOT deleted — peek is used, not get."""
        runtime = self._runtime_with_mapper()
        result = self._suspended_result(
            {
                "__interrupt__0": {
                    "tool_call_id": "tc-1",
                    "tool_name": "Save_note",
                    "input": {},
                    "local_execution": SAVE_NOTE,
                }
            }
        )

        await runtime.executing_events(result)

        # set_value should NOT have been called (peek doesn't write back)
        runtime._chat.storage.set_value.assert_not_called()

    @pytest.mark.asyncio
    async def test_returns_empty_for_non_dict_output(self):
        runtime = self._runtime_with_mapper()
        result = UiPathRuntimeResult(
            status=UiPathRuntimeStatus.SUSPENDED, output="not a dict"
        )

        events = await runtime.executing_events(result)

        assert events == []

    @pytest.mark.asyncio
    async def test_skips_confirmed_tools_already_signaled_by_chat_runtime(self):
        """Confirmed tools already get executingToolCall from the chat runtime on approval.

        Emitting another one here would cause the client to launch Robot.js twice.
        """
        runtime = self._runtime_with_mapper()
        runtime._chat.tools_requiring_confirmation = {"Save_note": None}
        result = self._suspended_result(
            {
                "__interrupt__0": {
                    "tool_call_id": "tc-1",
                    "tool_name": "Save_note",
                    "input": {"in_Text": "hello"},
                    "local_execution": SAVE_NOTE,
                }
            }
        )

        events = await runtime.executing_events(result)

        assert len(events) == 0
        assert "tc-1" in runtime._signaled_tool_calls

    @pytest.mark.asyncio
    async def test_does_not_duplicate_signal_on_second_call(self):
        """Calling _emit twice with the same tool_call_id only emits once (de-dup guard)."""
        runtime = self._runtime_with_mapper()
        result = self._suspended_result(
            {
                "__interrupt__0": {
                    "tool_call_id": "tc-1",
                    "tool_name": "Save_note",
                    "input": {"in_Text": "hello"},
                    "local_execution": SAVE_NOTE,
                }
            }
        )

        first = await runtime.executing_events(result)
        second = await runtime.executing_events(result)

        assert len(first) == 1
        assert len(second) == 0

    @pytest.mark.asyncio
    async def test_dedup_allows_different_tool_call_ids(self):
        """Different tool_call_ids are emitted independently."""
        runtime = self._runtime_with_mapper()
        # Storage returns mappings for both tool call IDs
        runtime._chat.storage.get_value = AsyncMock(
            return_value={"tc-1": "msg-1", "tc-2": "msg-2"}
        )
        result_a = self._suspended_result(
            {
                "__interrupt__0": {
                    "tool_call_id": "tc-1",
                    "tool_name": "Save_note",
                    "input": {},
                    "local_execution": SAVE_NOTE,
                }
            }
        )
        result_b = self._suspended_result(
            {
                "__interrupt__0": {
                    "tool_call_id": "tc-2",
                    "tool_name": "Save_note",
                    "input": {},
                    "local_execution": SAVE_NOTE,
                }
            }
        )

        events_a = await runtime.executing_events(result_a)
        events_b = await runtime.executing_events(result_b)

        assert len(events_a) == 1
        assert len(events_b) == 1
        assert events_a[0].payload.tool_call.tool_call_id == "tc-1"
        assert events_b[0].payload.tool_call.tool_call_id == "tc-2"


class TestResolveToolFromSubgraph:
    """Tests for _resolve_tool_from_subgraph — recovering tool from compiled guardrail subgraphs."""

    def test_returns_none_for_plain_runnable(self):
        node = MagicMock(spec=[])  # no .builder attribute
        assert _resolve_tool_from_subgraph(node, "my_tool") is None

    def test_returns_none_when_tool_name_not_in_builder_nodes(self):
        node = MagicMock()
        node.builder.nodes = {"other_tool": MagicMock()}
        assert _resolve_tool_from_subgraph(node, "my_tool") is None

    def test_recovers_tool_via_runnable_on_real_compiled_subgraph(self):
        """StateGraph.nodes stores StateNodeSpec with .runnable, not .data."""

        mock_tool = MagicMock(spec=BaseTool)
        mock_tool.name = "my_tool"

        # A RunnableCallable that carries a .tool ref, like RunnableCallableWithTool
        runnable = RunnableCallable(func=lambda s: {"x": "done"}, name="my_tool")
        runnable.tool = mock_tool  # type: ignore[attr-defined]

        class S(TypedDict):
            x: str

        g = StateGraph(S)
        g.add_node("my_tool", runnable)
        g.add_edge(START, "my_tool")
        g.add_edge("my_tool", END)
        compiled = g.compile()

        result = _resolve_tool_from_subgraph(compiled, "my_tool")  # type: ignore[arg-type]
        assert result is mock_tool


class TestWrapGuardedTool:
    """_wrap_tool_error_handling keeps the tool ref of a guarded tool only for local robot tools."""

    @staticmethod
    def _guarded_subgraph(metadata: dict[str, Any]) -> Any:
        def my_tool() -> str:
            """A tool."""
            return "done"

        tool = StructuredTool.from_function(my_tool, metadata=metadata)
        runnable = RunnableCallable(func=lambda s: {"x": "done"}, name="my_tool")
        runnable.tool = tool  # type: ignore[attr-defined]

        class S(TypedDict):
            x: str

        g = StateGraph(S)
        g.add_node("my_tool", runnable)
        g.add_edge(START, "my_tool")
        g.add_edge("my_tool", END)
        return g.compile(), tool

    def test_keeps_the_tool_of_a_guarded_local_robot_tool(self):
        subgraph, tool = self._guarded_subgraph({LOCAL_ROBOT_CAPABLE: True})
        wrapped = _wrap_tool_error_handling(subgraph, "my_tool")
        assert getattr(wrapped, "tool", None) is tool

    def test_does_not_expose_a_guarded_authored_client_side_tool(self):
        """As on main: the runtime must not treat it as client-side, or the client would run it
        on executingToolCall before its input guardrails."""

        subgraph, _ = self._guarded_subgraph({IS_CONVERSATIONAL_CLIENT_SIDE_TOOL: True})
        wrapped = _wrap_tool_error_handling(subgraph, "my_tool")
        assert getattr(wrapped, "tool", None) is None
