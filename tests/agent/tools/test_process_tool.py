"""Tests for process_tool.py."""

import json
import os
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import ToolCall
from langgraph.types import Command
from uipath.agent.models.agent import (
    AgentProcessToolProperties,
    AgentProcessToolResourceConfig,
    AgentToolType,
)
from uipath.eval.mocks._mock_runtime import (
    clear_execution_context,
    set_execution_context,
)
from uipath.eval.mocks._types import (
    LLMMockingStrategy,
    MockingContext,
    ToolSimulation,
)
from uipath.platform.attachments import Attachment
from uipath.platform.common import WaitJob
from uipath.platform.orchestrator import Job
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.react.types import AgentGraphState, InnerAgentGraphState
from uipath_langchain.agent.tools.process_tool import create_process_tool
from uipath_langchain.agent.tools.tool_node import AsyncToolWrapperWithState


@pytest.fixture
def process_resource():
    """Create a minimal process tool resource config."""
    return AgentProcessToolResourceConfig(
        type=AgentToolType.PROCESS,
        name="test_process",
        description="Test process description",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
        properties=AgentProcessToolProperties(
            process_name="MyProcess",
            folder_path="/Shared/MyFolder",
        ),
    )


@pytest.fixture
def flow_resource():
    """Create a process tool resource config of type Flow (Maestro Flow release)."""
    return AgentProcessToolResourceConfig(
        type=AgentToolType.FLOW,
        name="test_flow",
        description="Test flow description",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
        properties=AgentProcessToolProperties(
            process_name="MyFlow",
            folder_path="/Shared/Flows",
        ),
    )


@pytest.fixture
def function_resource():
    """Create a process tool resource config of type Function (coded function release)."""
    return AgentProcessToolResourceConfig(
        type=AgentToolType.FUNCTION,
        name="test_function",
        description="Test function description",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
        properties=AgentProcessToolProperties(
            process_name="MyFunction",
            folder_path="/Shared/Functions",
        ),
    )


@pytest.fixture
def process_resource_with_inputs():
    """Create a process tool resource config with input arguments."""
    return AgentProcessToolResourceConfig(
        type=AgentToolType.PROCESS,
        name="data_processor",
        description="Process data with arguments",
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "count": {"type": "integer"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {
                "result": {"type": "string"},
            },
        },
        properties=AgentProcessToolProperties(
            process_name="DataProcessor",
            folder_path="/Shared/DataFolder",
        ),
    )


class TestProcessToolMetadata:
    """Test that process tool has correct metadata for observability."""

    def test_process_tool_has_metadata(self, process_resource):
        """Test that process tool has metadata dict."""
        tool = create_process_tool(process_resource)

        assert tool.metadata is not None
        assert isinstance(tool.metadata, dict)

    def test_process_tool_metadata_has_tool_type(self, process_resource):
        """Test that metadata contains tool_type derived from resource type."""
        tool = create_process_tool(process_resource)
        assert tool.metadata is not None
        assert tool.metadata["tool_type"] == "process"

    def test_process_tool_metadata_has_display_name(self, process_resource):
        """Test that metadata contains display_name from process_name."""
        tool = create_process_tool(process_resource)
        assert tool.metadata is not None
        assert tool.metadata["display_name"] == "MyProcess"

    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "/Shared/TestFolder"})
    def test_process_tool_metadata_has_folder_path(self, process_resource):
        """Test that metadata contains folder_path for span attributes."""
        tool = create_process_tool(process_resource)
        assert tool.metadata is not None
        assert tool.metadata["folder_path"] == "/Shared/TestFolder"

    def test_process_tool_metadata_has_span_context(self, process_resource):
        """Test that metadata contains _span_context dict for tracing."""
        tool = create_process_tool(process_resource)
        assert tool.metadata is not None
        assert "_span_context" in tool.metadata
        assert isinstance(tool.metadata["_span_context"], dict)

    def test_process_tool_metadata_tool_type_uses_resource_type(self):
        """Test that tool_type is derived from resource.type.lower()."""
        resource = AgentProcessToolResourceConfig(
            type=AgentToolType.PROCESS,
            name="test_process",
            description="Test",
            input_schema={"type": "object", "properties": {}},
            output_schema={"type": "object", "properties": {}},
            properties=AgentProcessToolProperties(
                process_name="MyProcess",
                folder_path="/Shared",
            ),
        )
        tool = create_process_tool(resource)
        assert tool.metadata is not None
        assert tool.metadata["tool_type"] == resource.type.lower()


class TestProcessToolInvocation:
    """Test process tool invocation behavior: invoke then interrupt."""

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "/Shared/MyFolder"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_invoke_calls_processes_invoke_async(
        self, mock_uipath_class, mock_interrupt, process_resource
    ):
        """Test that invoking the tool calls client.processes.invoke_async."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key-123"
        mock_job.folder_key = "folder-key-123"

        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(return_value=None)
        mock_uipath_class.return_value = mock_client

        mock_interrupt.return_value = mock_resumed_job

        tool = create_process_tool(process_resource)
        await tool.ainvoke({})

        mock_client.processes.invoke_async.assert_called_once_with(
            name="MyProcess",
            input_arguments={},
            folder_path="/Shared/MyFolder",
            attachments=[],
            parent_span_id=None,
            parent_operation_id=None,
            run_as_me=None,
            entry_point_path=None,
        )

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_invoke_forwards_the_configured_entry_point(
        self, mock_uipath_class, mock_interrupt, process_resource
    ):
        """A stored entry point reaches StartJobs; without it Orchestrator runs the release default."""
        process_resource.properties.entry_point_path = "Workflows/Main.xaml"

        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key-123"
        mock_job.folder_key = "folder-key-123"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(return_value=None)
        mock_uipath_class.return_value = mock_client

        resumed = MagicMock(spec=Job)
        resumed.state = "successful"
        mock_interrupt.return_value = resumed

        tool = create_process_tool(process_resource)
        await tool.ainvoke({})

        _, kwargs = mock_client.processes.invoke_async.call_args
        assert kwargs["entry_point_path"] == "Workflows/Main.xaml"

    def test_metadata_carries_the_entry_point(self, process_resource):
        process_resource.properties.entry_point_path = "Workflows/Main.xaml"

        tool = create_process_tool(process_resource)

        assert tool.metadata is not None
        assert tool.metadata["entry_point_path"] == "Workflows/Main.xaml"

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_invoke_interrupts_with_wait_job(
        self, mock_uipath_class, mock_interrupt, process_resource
    ):
        """Test that after invoking, the tool interrupts with WaitJobRaw."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key-456"
        mock_job.folder_key = "folder-key-456"

        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(return_value=None)
        mock_uipath_class.return_value = mock_client

        mock_interrupt.return_value = mock_resumed_job

        tool = create_process_tool(process_resource)
        await tool.ainvoke({})

        mock_interrupt.assert_called_once()
        wait_job_arg = mock_interrupt.call_args[0][0]
        assert isinstance(wait_job_arg, WaitJob)
        assert wait_job_arg.job == mock_job
        assert wait_job_arg.process_folder_key == "folder-key-456"

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "/Shared/DataFolder"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_invoke_passes_input_arguments(
        self, mock_uipath_class, mock_interrupt, process_resource_with_inputs
    ):
        """Test that input arguments are correctly passed to invoke_async."""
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

        tool = create_process_tool(process_resource_with_inputs)
        await tool.ainvoke({"name": "test-data", "count": 42})

        call_kwargs = mock_client.processes.invoke_async.call_args[1]
        assert call_kwargs["input_arguments"] == {"name": "test-data", "count": 42}
        assert call_kwargs["name"] == "DataProcessor"
        assert call_kwargs["folder_path"] == "/Shared/DataFolder"

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_invoke_returns_output_from_extract(
        self, mock_uipath_class, mock_interrupt, process_resource
    ):
        """Test that the tool returns the extracted job output on success."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key"
        mock_job.folder_key = "folder-key"

        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(
            return_value='{"output_arg": "value123"}'
        )
        mock_uipath_class.return_value = mock_client

        mock_interrupt.return_value = mock_resumed_job

        tool = create_process_tool(process_resource)
        result = await tool.ainvoke({})

        assert result == {"output_arg": "value123"}

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_invoke_returns_error_message_on_faulted_job(
        self, mock_uipath_class, mock_interrupt, process_resource
    ):
        """Test that the tool returns an error message string when the job is faulted."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key"
        mock_job.folder_key = "folder-key"

        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "faulted"
        mock_resumed_job.job_error = None
        mock_resumed_job.info = "Something went wrong in the workflow"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_uipath_class.return_value = mock_client

        mock_interrupt.return_value = mock_resumed_job

        tool = create_process_tool(process_resource)
        result = await tool.ainvoke({})

        assert isinstance(result, str)
        assert "Something went wrong in the workflow" in result


class TestProcessToolSpanContext:
    """Test that _span_context is properly wired for tracing."""

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_span_context_parent_span_id_passed_to_invoke(
        self, mock_uipath_class, mock_interrupt, process_resource
    ):
        """Test that parent_span_id from _span_context is forwarded to invoke_async."""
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

        tool = create_process_tool(process_resource)
        assert tool.metadata is not None

        # Simulate tracing setting parent_span_id via the shared _span_context
        tool.metadata["_span_context"]["parent_span_id"] = "span-abc-123"

        await tool.ainvoke({})

        call_kwargs = mock_client.processes.invoke_async.call_args[1]
        assert call_kwargs["parent_span_id"] == "span-abc-123"

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_span_context_consumed_after_invoke(
        self, mock_uipath_class, mock_interrupt, process_resource
    ):
        """Test that parent_span_id is popped (consumed) from _span_context after use."""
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

        tool = create_process_tool(process_resource)
        assert tool.metadata is not None
        tool.metadata["_span_context"]["parent_span_id"] = "span-xyz"

        await tool.ainvoke({})

        # parent_span_id should be consumed (popped) after invocation
        assert "parent_span_id" not in tool.metadata["_span_context"]

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_span_context_defaults_to_none_when_empty(
        self, mock_uipath_class, mock_interrupt, process_resource
    ):
        """Test that parent_span_id defaults to None when _span_context is empty."""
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

        tool = create_process_tool(process_resource)
        # Don't set any parent_span_id
        await tool.ainvoke({})

        call_kwargs = mock_client.processes.invoke_async.call_args[1]
        assert call_kwargs["parent_span_id"] is None


class TestProcessToolRunAsMe:
    """Test RunAsMe propagation passed top-down from tool factory."""

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_run_as_me_true_passed_to_invoke(
        self,
        mock_uipath_class,
        mock_interrupt,
        process_resource,
    ):
        """Test RunAsMe=True is forwarded to invoke_async when set."""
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

        tool = create_process_tool(process_resource, run_as_me=True)
        await tool.ainvoke({})

        call_kwargs = mock_client.processes.invoke_async.call_args[1]
        assert call_kwargs["run_as_me"] is True

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_run_as_me_false_sends_none(
        self,
        mock_uipath_class,
        mock_interrupt,
        process_resource,
    ):
        """Test RunAsMe=None when run_as_me=False (default)."""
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

        tool = create_process_tool(process_resource, run_as_me=False)
        await tool.ainvoke({})

        call_kwargs = mock_client.processes.invoke_async.call_args[1]
        assert call_kwargs["run_as_me"] is None

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_run_as_me_default_sends_none(
        self,
        mock_uipath_class,
        mock_interrupt,
        process_resource,
    ):
        """Test RunAsMe=None when run_as_me not specified (default)."""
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

        tool = create_process_tool(process_resource)
        await tool.ainvoke({})

        call_kwargs = mock_client.processes.invoke_async.call_args[1]
        assert call_kwargs["run_as_me"] is None


class TestProcessToolFlowType:
    """Test that a Flow-type resource flows through create_process_tool correctly."""

    def test_flow_tool_metadata_has_flow_tool_type(self, flow_resource):
        """A Flow resource produces a tool with metadata.tool_type == 'flow'."""
        tool = create_process_tool(flow_resource)
        assert tool.metadata is not None
        assert tool.metadata["tool_type"] == "flow"

    def test_flow_tool_metadata_has_display_name(self, flow_resource):
        """Flow tool metadata exposes the process_name as display_name."""
        tool = create_process_tool(flow_resource)
        assert tool.metadata is not None
        assert tool.metadata["display_name"] == "MyFlow"

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "/Shared/Flows"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_flow_tool_invokes_processes_invoke_async(
        self, mock_uipath_class, mock_interrupt, flow_resource
    ):
        """Flow tool invokes client.processes.invoke_async (same path as Process)."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "flow-job-key"
        mock_job.folder_key = "flow-folder-key"

        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(return_value=None)
        mock_uipath_class.return_value = mock_client

        mock_interrupt.return_value = mock_resumed_job

        tool = create_process_tool(flow_resource)
        await tool.ainvoke({})

        mock_client.processes.invoke_async.assert_called_once_with(
            name="MyFlow",
            input_arguments={},
            folder_path="/Shared/Flows",
            attachments=[],
            parent_span_id=None,
            parent_operation_id=None,
            run_as_me=None,
            entry_point_path=None,
        )

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_flow_tool_uses_non_agent_bts_key(
        self, mock_uipath_class, mock_interrupt, flow_resource
    ):
        """Flow tool stores the BTS tracking key under 'wait_for_job_key' (not agent variant)."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "flow-job-key"
        mock_job.folder_key = "flow-folder-key"

        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(return_value=None)
        mock_uipath_class.return_value = mock_client

        mock_interrupt.return_value = mock_resumed_job

        tool = create_process_tool(flow_resource)
        assert tool.metadata is not None

        await tool.ainvoke({})

        bts_context = tool.metadata["_bts_context"]
        assert bts_context.get("wait_for_job_key") == "flow-job-key"
        assert "wait_for_agent_job_key" not in bts_context


class TestProcessToolFunctionType:
    """Test that a Function-type resource flows through create_process_tool correctly."""

    def test_function_tool_metadata_has_function_tool_type(self, function_resource):
        """A Function resource produces a tool with metadata.tool_type == 'function'."""
        tool = create_process_tool(function_resource)
        assert tool.metadata is not None
        assert tool.metadata["tool_type"] == "function"

    def test_function_tool_metadata_has_display_name(self, function_resource):
        """Function tool metadata exposes the process_name as display_name."""
        tool = create_process_tool(function_resource)
        assert tool.metadata is not None
        assert tool.metadata["display_name"] == "MyFunction"

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"UIPATH_FOLDER_PATH": "/Shared/Functions"})
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_function_tool_invokes_processes_invoke_async(
        self, mock_uipath_class, mock_interrupt, function_resource
    ):
        """Function tool invokes client.processes.invoke_async (same path as Process)."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "function-job-key"
        mock_job.folder_key = "function-folder-key"

        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(return_value=None)
        mock_uipath_class.return_value = mock_client

        mock_interrupt.return_value = mock_resumed_job

        tool = create_process_tool(function_resource)
        await tool.ainvoke({})

        mock_client.processes.invoke_async.assert_called_once_with(
            name="MyFunction",
            input_arguments={},
            folder_path="/Shared/Functions",
            attachments=[],
            parent_span_id=None,
            parent_operation_id=None,
            run_as_me=None,
            entry_point_path=None,
        )

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_function_tool_uses_non_agent_bts_key(
        self, mock_uipath_class, mock_interrupt, function_resource
    ):
        """Function tool stores the BTS tracking key under 'wait_for_job_key' (not agent variant)."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "function-job-key"
        mock_job.folder_key = "function-folder-key"

        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(return_value=None)
        mock_uipath_class.return_value = mock_client

        mock_interrupt.return_value = mock_resumed_job

        tool = create_process_tool(function_resource)
        assert tool.metadata is not None

        await tool.ainvoke({})

        bts_context = tool.metadata["_bts_context"]
        assert bts_context.get("wait_for_job_key") == "function-job-key"
        assert "wait_for_agent_job_key" not in bts_context


_VALID_ATTACHMENT_ID = "550e8400-e29b-41d4-a716-446655440000"
_INVENTED_ATTACHMENT_ID = "att_rcgp_pdf_bmo10277993standard23p_001"

_JOB_ATTACHMENT_DEFINITION: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ID": {"type": "string"},
        "FullName": {"type": "string"},
        "MimeType": {"type": "string"},
    },
    "required": ["ID", "FullName", "MimeType"],
}


@pytest.fixture
def attachment_output_resource():
    """A process tool whose output holds job attachments (PC-5881)."""
    return AgentProcessToolResourceConfig(
        type=AgentToolType.PROCESS,
        name="RCGP Feed PDF",
        description="Feed a PDF",
        input_schema={"type": "object", "properties": {}},
        output_schema={
            "type": "object",
            "properties": {
                "pdf": {"$ref": "#/definitions/job-attachment"},
                "pages": {
                    "type": "array",
                    "items": {"$ref": "#/definitions/job-attachment"},
                },
            },
            "definitions": {"job-attachment": _JOB_ATTACHMENT_DEFINITION},
        },
        properties=AgentProcessToolProperties(
            process_name="RCGPFeedPDF",
            folder_path="/Shared",
        ),
    )


def _attachment_output() -> dict[str, Any]:
    """A tool output with one invented (non-UUID) and one valid attachment id."""
    return {
        "pdf": {
            "ID": _INVENTED_ATTACHMENT_ID,
            "FullName": "statement.pdf",
            "MimeType": "application/pdf",
        },
        "pages": [
            {
                "ID": _VALID_ATTACHMENT_ID,
                "FullName": "page1.pdf",
                "MimeType": "application/pdf",
            }
        ],
    }


def _tool_call(tool_name: str) -> ToolCall:
    return ToolCall(name=tool_name, args={}, id="call-1", type="tool_call")


def _empty_state() -> AgentGraphState:
    return AgentGraphState(messages=[], inner_state=InnerAgentGraphState())


class TestProcessToolOutputAttachments:
    """Output attachments a process tool returns, real or simulated (PC-5881)."""

    @pytest.mark.asyncio
    async def test_simulated_output_with_invented_attachment_id_does_not_fail_run(
        self, attachment_output_resource
    ):
        """A simulated tool's non-UUID attachment id is left out, not fatal."""

        async def fake_generate(llm: Any, messages: Any, **kwargs: Any) -> Any:
            return _attachment_output()

        tool = create_process_tool(attachment_output_resource)
        set_execution_context(
            MockingContext(
                strategy=LLMMockingStrategy(
                    prompt="simulate it",
                    tools_to_simulate=[ToolSimulation(name="RCGP Feed PDF")],
                ),
                name="run",
                inputs={},
            ),
            MagicMock(),
            "exec-sim",
        )
        try:
            with (
                patch("uipath.eval.mocks._llm_mocker.UiPath", MagicMock()),
                patch(
                    "uipath.eval.mocks._llm_mocker.UiPathLlmChatService", MagicMock()
                ),
                patch(
                    "uipath.eval.mocks._llm_mocker.generate_structured_output",
                    fake_generate,
                ),
                # a simulated tool must not start a job
                patch(
                    "uipath_langchain.agent.tools.process_tool.UiPath",
                    MagicMock(side_effect=AssertionError),
                ),
            ):
                wrapper = cast(AsyncToolWrapperWithState, cast(Any, tool).awrapper)
                result = await wrapper(tool, _tool_call(tool.name), _empty_state())
        finally:
            clear_execution_context()

        assert isinstance(result, Command)
        update = result.update
        assert isinstance(update, dict)
        assert _INVENTED_ATTACHMENT_ID in update["messages"][0].content
        job_attachments = update["inner_state"]["job_attachments"]
        assert list(job_attachments) == [_VALID_ATTACHMENT_ID]
        assert isinstance(job_attachments[_VALID_ATTACHMENT_ID], Attachment)

    @pytest.mark.asyncio
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch("uipath_langchain.agent.tools.process_tool.UiPath")
    async def test_real_output_with_invalid_attachment_id_still_fails_as_system(
        self, mock_uipath_class, mock_interrupt, attachment_output_resource
    ):
        """A real tool returning a non-UUID attachment id still fails the run."""
        mock_job = MagicMock(spec=Job)
        mock_job.key = "job-key"
        mock_job.folder_key = "folder-key"
        mock_resumed_job = MagicMock(spec=Job)
        mock_resumed_job.state = "successful"

        mock_client = MagicMock()
        mock_client.processes.invoke_async = AsyncMock(return_value=mock_job)
        mock_client.jobs.extract_output_async = AsyncMock(
            return_value=json.dumps(_attachment_output())
        )
        mock_uipath_class.return_value = mock_client
        mock_interrupt.return_value = mock_resumed_job

        tool = create_process_tool(attachment_output_resource)
        wrapper = cast(AsyncToolWrapperWithState, cast(Any, tool).awrapper)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await wrapper(tool, _tool_call(tool.name), _empty_state())

        error_info = exc_info.value.error_info
        assert error_info.category == UiPathErrorCategory.SYSTEM
        assert error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_ATTACHMENT_ID
        )
        assert _INVENTED_ATTACHMENT_ID in error_info.detail
