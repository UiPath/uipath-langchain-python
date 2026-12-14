"""Tests for deeprag_tool.py module."""

import os
import uuid
from typing import cast
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.messages.tool import tool_call
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, create_model
from uipath.agent.models.agent import (
    AgentContextQuerySetting,
    AgentInternalDeepRagSettings,
    AgentInternalDeepRagToolProperties,
    AgentInternalToolResourceConfig,
    AgentInternalToolType,
    CitationMode,
    DeepRagCitationModeSetting,
    DeepRagFileExtension,
    DeepRagFileExtensionSetting,
)
from uipath.platform.common import CreateDeepRag
from uipath.platform.context_grounding.context_grounding_index import (
    ContextGroundingIndex,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from uipath_langchain.agent.tools.internal_tools.deeprag_tool import (
    create_deeprag_tool,
)
from uipath_langchain.agent.tools.static_args import StaticArgsHandler
from uipath_langchain.agent.tools.structured_tool_with_argument_properties import (
    StructuredToolWithArgumentProperties,
)
from uipath_langchain.agent.tools.tool_node import AsyncToolWrapperWithState

_ATTACHMENT_ARG = {
    "ID": "6f1d2c3b-0a9e-4b8c-9d7e-5f4a3b2c1d0e",
    "FullName": "test.pdf",
    "MimeType": "application/pdf",
}


class MockAttachment(BaseModel):
    """Mock attachment model for testing."""

    model_config = ConfigDict(populate_by_name=True)

    ID: str = Field(alias="ID")
    FullName: str = Field(alias="FullName")
    MimeType: str = Field(alias="MimeType")


class TestCreateDeepRagTool:
    """Test cases for create_deeprag_tool function."""

    @pytest.fixture
    def mock_llm(self):
        """Fixture for mock LLM."""
        return AsyncMock()

    @pytest.fixture
    def deeprag_settings_static_query(self):
        """Fixture for DeepRAG settings with static query."""
        return AgentInternalDeepRagSettings(
            context_type="attachment",
            query=AgentContextQuerySetting(
                value="What are the main points?", variant="static"
            ),
            folder_path_prefix=None,
            citation_mode=DeepRagCitationModeSetting(value=CitationMode.INLINE),
            file_extension=DeepRagFileExtensionSetting(value=DeepRagFileExtension.PDF),
        )

    @pytest.fixture
    def deeprag_settings_dynamic_query(self):
        """Fixture for DeepRAG settings with dynamic query."""
        return AgentInternalDeepRagSettings(
            context_type="attachment",
            query=AgentContextQuerySetting(
                description="Enter your query", variant="dynamic"
            ),
            folder_path_prefix=None,
            citation_mode=DeepRagCitationModeSetting(value=CitationMode.SKIP),
            file_extension=DeepRagFileExtensionSetting(value=DeepRagFileExtension.TXT),
        )

    @pytest.fixture
    def resource_config_static(self, deeprag_settings_static_query):
        """Fixture for resource configuration with static query."""
        input_schema = {
            "type": "object",
            "properties": {"attachment": {"type": "object"}},
            "required": ["attachment"],
        }
        output_schema = {"type": "object", "properties": {"text": {"type": "string"}}}

        properties = AgentInternalDeepRagToolProperties(
            tool_type=AgentInternalToolType.DEEP_RAG,
            settings=deeprag_settings_static_query,
        )

        return AgentInternalToolResourceConfig(
            name="deeprag_static",
            description="Analyze document with DeepRAG (static query)",
            input_schema=input_schema,
            output_schema=output_schema,
            properties=properties,
        )

    @pytest.fixture
    def resource_config_dynamic(self, deeprag_settings_dynamic_query):
        """Fixture for resource configuration with dynamic query."""
        input_schema = {
            "type": "object",
            "properties": {"attachment": {"type": "object"}},
            "required": ["attachment"],
        }
        output_schema = {
            "type": "object",
            "properties": {"content": {"type": "string"}},
        }

        properties = AgentInternalDeepRagToolProperties(
            tool_type=AgentInternalToolType.DEEP_RAG,
            settings=deeprag_settings_dynamic_query,
        )

        return AgentInternalToolResourceConfig(
            name="deeprag_dynamic",
            description="Analyze document with DeepRAG (dynamic query)",
            input_schema=input_schema,
            output_schema=output_schema,
            properties=properties,
        )

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.deeprag_tool.UiPath")
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch(
        "uipath_langchain.agent.tools.internal_tools.deeprag_tool.mockable",
        lambda **kwargs: lambda f: f,
    )
    @patch.dict(os.environ, {"UIPATH_FEATURE_DisableDeepRagFromAttachments": "1"})
    async def test_create_deeprag_tool_static_query_index_ready(
        self,
        mock_interrupt,
        mock_uipath_class,
        mock_get_wrapper,
        resource_config_static,
        mock_llm,
    ):
        """Test DeepRAG tool with static query when index is immediately ready."""
        # Setup mocks
        mock_uipath = AsyncMock()
        mock_uipath_class.return_value = mock_uipath

        mock_index = ContextGroundingIndex(
            id=str(uuid.uuid4()),
            name="ephemeral-index-123",
            last_ingestion_status="Successful",
        )

        mock_uipath.context_grounding.create_ephemeral_index_async = AsyncMock(
            return_value=mock_index
        )

        # Index is ready → ReadyEphemeralIndex skips interrupt() (no scratchpad in tests).
        # Only create_deeprag calls interrupt().
        mock_interrupt.side_effect = [
            {"text": "Deep RAG analysis result"},
        ]

        mock_wrapper = Mock()
        mock_get_wrapper.return_value = mock_wrapper

        # Create tool
        tool = create_deeprag_tool(resource_config_static, mock_llm)

        # Verify tool creation
        assert tool.name == "deeprag_static"
        assert tool.description == "Analyze document with DeepRAG (static query)"

        # Test tool execution
        mock_attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="test.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        result = await tool.coroutine(attachment=mock_attachment)

        # Verify result
        assert result == {"text": "Deep RAG analysis result"}

        # Verify ephemeral index was created
        mock_uipath.context_grounding.create_ephemeral_index_async.assert_called_once()
        call_kwargs = (
            mock_uipath.context_grounding.create_ephemeral_index_async.call_args.kwargs
        )
        assert call_kwargs["usage"] == "DeepRAG"
        assert mock_attachment.ID in call_kwargs["attachments"]

        # Only create_deeprag calls interrupt(); index was instant-resumed
        assert mock_interrupt.call_count == 1

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.deeprag_tool.UiPath")
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch(
        "uipath_langchain.agent.tools.internal_tools.deeprag_tool.mockable",
        lambda **kwargs: lambda f: f,
    )
    @patch.dict(os.environ, {"UIPATH_FEATURE_DisableDeepRagFromAttachments": "1"})
    async def test_create_deeprag_tool_static_query_wait_for_ingestion(
        self,
        mock_interrupt,
        mock_uipath_class,
        mock_get_wrapper,
        resource_config_static,
        mock_llm,
    ):
        """Test DeepRAG tool with static query when index needs to wait for ingestion."""
        # Setup mocks
        mock_uipath = AsyncMock()
        mock_uipath_class.return_value = mock_uipath

        pending_id = str(uuid.uuid4())
        mock_index_pending = ContextGroundingIndex(
            id=pending_id,
            name="ephemeral-index-456",
            last_ingestion_status="InProgress",
        )

        mock_index_complete = {
            "id": mock_index_pending.id,
            "name": mock_index_pending.name,
            "last_ingestion_status": "Successful",
        }

        mock_uipath.context_grounding.create_ephemeral_index_async = AsyncMock(
            return_value=mock_index_pending
        )

        # First interrupt returns completed index, second returns DeepRAG result
        mock_interrupt.side_effect = [
            mock_index_complete,
            {"text": "Deep RAG analysis after waiting"},
        ]

        mock_wrapper = Mock()
        mock_get_wrapper.return_value = mock_wrapper

        # Create tool
        tool = create_deeprag_tool(resource_config_static, mock_llm)

        # Test tool execution
        mock_attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="test.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        result = await tool.coroutine(attachment=mock_attachment)

        # Verify result
        assert result == {"text": "Deep RAG analysis after waiting"}

        # Verify interrupt was called twice (WaitEphemeralIndex + CreateDeepRag)
        assert mock_interrupt.call_count == 2

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.deeprag_tool.UiPath")
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch(
        "uipath_langchain.agent.tools.internal_tools.deeprag_tool.mockable",
        lambda **kwargs: lambda f: f,
    )
    @patch.dict(os.environ, {"UIPATH_FEATURE_DisableDeepRagFromAttachments": "1"})
    async def test_create_deeprag_tool_dynamic_query(
        self,
        mock_interrupt,
        mock_uipath_class,
        mock_get_wrapper,
        resource_config_dynamic,
        mock_llm,
    ):
        """Test DeepRAG tool with dynamic query."""
        # Setup mocks
        mock_uipath = AsyncMock()
        mock_uipath_class.return_value = mock_uipath

        mock_index = ContextGroundingIndex(
            id=str(uuid.uuid4()),
            name="ephemeral-index-789",
            last_ingestion_status="Successful",
        )

        mock_uipath.context_grounding.create_ephemeral_index_async = AsyncMock(
            return_value=mock_index
        )

        # Index is ready → ReadyEphemeralIndex skips interrupt(). Only create_deeprag fires.
        mock_interrupt.side_effect = [
            {"content": "Dynamic query result"},
        ]

        mock_wrapper = Mock()
        mock_get_wrapper.return_value = mock_wrapper

        # Create tool
        tool = create_deeprag_tool(resource_config_dynamic, mock_llm)

        # Test tool execution with dynamic query
        mock_attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="test.txt", MimeType="text/plain"
        )

        assert tool.coroutine is not None
        result = await tool.coroutine(
            attachment=mock_attachment, query="What is the summary?"
        )

        # Verify result
        assert result == {"content": "Dynamic query result"}

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    async def test_create_deeprag_tool_missing_attachment(
        self, mock_get_wrapper, resource_config_static, mock_llm
    ):
        """Test tool execution fails when attachment is missing."""
        mock_wrapper = Mock()
        mock_get_wrapper.return_value = mock_wrapper

        tool = create_deeprag_tool(resource_config_static, mock_llm)

        assert tool.coroutine is not None
        with pytest.raises(ValueError, match="Argument 'attachment' is not available"):
            await tool.coroutine()

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.deeprag_tool.interrupt")
    @pytest.mark.parametrize("query", ["", "  \n"])
    async def test_empty_llm_query_is_a_tool_error(
        self, mock_interrupt, mock_get_wrapper, resource_config_dynamic, mock_llm, query
    ):
        tool = create_deeprag_tool(resource_config_dynamic, mock_llm)

        result = await tool.ainvoke(
            tool_call(
                name=tool.name,
                args={"query": query, "attachment": _ATTACHMENT_ARG},
                id="call-1",
            )
        )

        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert "Argument 'query' is empty" in result.content
        assert "call the tool again" in result.content
        mock_interrupt.assert_not_called()

    @patch("uipath_langchain.agent.tools.internal_tools.deeprag_tool.interrupt")
    @pytest.mark.parametrize("query", ["", "   "])
    async def test_empty_static_query_is_a_user_error(
        self, mock_interrupt, resource_config_static, mock_llm, query
    ):
        resource_config_static.properties.settings.query = AgentContextQuerySetting(
            variant="static", value=query
        )
        tool = create_deeprag_tool(resource_config_static, mock_llm)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await tool.ainvoke(
                tool_call(
                    name=tool.name, args={"attachment": _ATTACHMENT_ARG}, id="call-1"
                )
            )

        error = exc_info.value.error_info
        assert error.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT
        )
        assert error.category == UiPathErrorCategory.USER
        assert "'deeprag_static'" in error.detail
        assert "tool settings" in error.detail
        assert "unexpected error" not in error.detail
        mock_interrupt.assert_not_called()

    @patch("uipath_langchain.agent.tools.internal_tools.deeprag_tool.interrupt")
    async def test_query_bound_to_empty_input_is_a_user_error(
        self, mock_interrupt, resource_config_static, mock_llm
    ):
        resource_config_static.properties.settings.query = AgentContextQuerySetting(
            variant="argument", value="{{task}}"
        )
        tool = create_deeprag_tool(resource_config_static, mock_llm)
        input_model = create_model("Input", task=(str, ...))
        handler = StaticArgsHandler()
        handler.initialize([tool], input_model(task=""), input_model)
        call = ToolCall(
            name=tool.name,
            args={"query": "model query", "attachment": _ATTACHMENT_ARG},
            id="call-1",
        )
        handler.apply_to_response([call])

        with pytest.raises(AgentRuntimeError) as exc_info:
            await tool.ainvoke(
                tool_call(name=call["name"], args=call["args"], id=call["id"])
            )

        error = exc_info.value.error_info
        assert error.category == UiPathErrorCategory.USER
        assert "agent input 'task'" in error.detail
        assert "'deeprag_static'" in error.detail
        mock_interrupt.assert_not_called()

    async def test_empty_llm_query_reaches_the_model_through_the_wrapper(
        self, resource_config_dynamic, mock_llm
    ):
        tool = create_deeprag_tool(resource_config_dynamic, mock_llm)
        assert isinstance(tool, StructuredToolWithArgumentProperties)
        assert tool.awrapper is not None
        wrapper = cast(AsyncToolWrapperWithState, tool.awrapper)
        call = tool_call(
            name=tool.name,
            args={"query": "", "attachment": _ATTACHMENT_ARG},
            id="call-1",
        )

        with patch(
            "uipath_langchain.agent.wrappers.job_attachment_wrapper.resolve_job_attachment_args",
            AsyncMock(return_value=None),
        ):
            command = await wrapper(tool, call, Mock())

        assert isinstance(command, Command)
        assert isinstance(command.update, dict)
        [message] = command.update["messages"]
        assert isinstance(message, ToolMessage)
        assert message.status == "error"
        assert "Argument 'query' is empty" in message.content
        assert command.update["inner_state"] == {"job_attachments": {}}

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    async def test_create_deeprag_tool_missing_attachment_id(
        self, mock_get_wrapper, resource_config_static, mock_llm
    ):
        """Test tool execution fails when attachment ID is missing."""
        mock_wrapper = Mock()
        mock_get_wrapper.return_value = mock_wrapper

        tool = create_deeprag_tool(resource_config_static, mock_llm)

        class AttachmentWithoutID(BaseModel):
            FullName: str
            MimeType: str

        mock_attachment = AttachmentWithoutID(
            FullName="test.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        with pytest.raises(ValueError, match="Attachment ID is required"):
            await tool.coroutine(attachment=mock_attachment)

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.deeprag_tool.UiPath")
    @patch("uipath_langchain._utils.durable_interrupt.decorator.interrupt")
    @patch(
        "uipath_langchain.agent.tools.internal_tools.deeprag_tool.mockable",
        lambda **kwargs: lambda f: f,
    )
    @patch.dict(
        os.environ,
        {
            "UIPATH_FOLDER_KEY": "test-folder-key",
            "UIPATH_FEATURE_DisableDeepRagFromAttachments": "1",
        },
    )
    async def test_create_ephemeral_index_passes_folder_key(
        self,
        mock_interrupt,
        mock_uipath_class,
        mock_get_wrapper,
        resource_config_static,
        mock_llm,
    ):
        """Test that create_ephemeral_index_async receives folder_key from the execution environment."""
        mock_uipath = AsyncMock()
        mock_uipath_class.return_value = mock_uipath

        mock_index = ContextGroundingIndex(
            id=str(uuid.uuid4()),
            name="ephemeral-index-folder",
            last_ingestion_status="Successful",
        )
        mock_uipath.context_grounding.create_ephemeral_index_async = AsyncMock(
            return_value=mock_index
        )
        mock_interrupt.side_effect = [{"text": "result"}]

        mock_wrapper = Mock()
        mock_get_wrapper.return_value = mock_wrapper

        tool = create_deeprag_tool(resource_config_static, mock_llm)
        mock_attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="test.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        await tool.coroutine(attachment=mock_attachment)

        call_kwargs = (
            mock_uipath.context_grounding.create_ephemeral_index_async.call_args.kwargs
        )
        assert call_kwargs["folder_key"] == "test-folder-key"

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.deeprag_tool.interrupt")
    @patch(
        "uipath_langchain.agent.tools.internal_tools.deeprag_tool.mockable",
        lambda **kwargs: lambda f: f,
    )
    async def test_create_deeprag_tool_from_attachments_default(
        self,
        mock_interrupt,
        mock_get_wrapper,
        resource_config_static,
        mock_llm,
    ):
        """Default (kill switch off) emits a single CreateDeepRag from-attachments interrupt."""
        mock_interrupt.side_effect = [{"text": "Deep RAG analysis result"}]
        mock_get_wrapper.return_value = Mock()

        tool = create_deeprag_tool(resource_config_static, mock_llm)

        attachment_id = str(uuid.uuid4())
        mock_attachment = MockAttachment(
            ID=attachment_id, FullName="test.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        result = await tool.coroutine(attachment=mock_attachment)

        assert result == {"text": "Deep RAG analysis result"}

        assert mock_interrupt.call_count == 1
        create_payload = mock_interrupt.call_args.args[0]
        assert isinstance(create_payload, CreateDeepRag)
        assert create_payload.attachments == [attachment_id]
        assert create_payload.prompt == "What are the main points?"

    @patch("uipath_langchain.agent.tools.internal_tools.deeprag_tool.interrupt")
    @patch(
        "uipath_langchain.agent.tools.internal_tools.deeprag_tool.mockable",
        lambda **kwargs: lambda f: f,
    )
    async def test_argument_query_uses_selected_input(
        self, mock_interrupt, resource_config_static, mock_llm
    ):
        resource_config_static.properties.settings.query = AgentContextQuerySetting(
            variant="argument", value="{{task}}"
        )
        tool = create_deeprag_tool(resource_config_static, mock_llm)
        input_model = create_model("Input", task=(str, ...))
        expected = "  exact {{literal}}\n task "
        handler = StaticArgsHandler()
        handler.initialize([tool], input_model(task=expected), input_model)
        call = ToolCall(name=tool.name, args={"query": "model query"}, id="call-1")
        handler.apply_to_response([call])
        attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="test.pdf", MimeType="application/pdf"
        )
        mock_interrupt.return_value = {"text": "done"}
        assert tool.coroutine is not None
        await tool.coroutine(**call["args"], attachment=attachment)
        assert mock_interrupt.call_args.args[0].prompt == expected
