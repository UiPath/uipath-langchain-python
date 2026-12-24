"""Tests for analyze_files_tool.py module."""

import asyncio
import base64
import hashlib
import io
import json
import logging
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from functools import partial
from threading import BoundedSemaphore
from typing import Any, cast
from unittest.mock import AsyncMock, Mock, patch

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.content import (
    ImageContentBlock,
    create_file_block,
    create_image_block,
)
from langchain_core.messages.tool import tool_call
from langchain_core.runnables.config import RunnableConfig
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import BaseChatOpenAI
from langgraph.constants import TAG_NOSTREAM
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field
from pypdfium2 import PdfDocument
from pytest_httpx import HTTPXMock
from uipath.agent.models.agent import (
    AgentInternalAnalyzeFilesToolProperties,
    AgentInternalToolResourceConfig,
    AgentInternalToolType,
    AgentToolStaticArgumentProperties,
)
from uipath.llm_client import UiPathAPIError, UiPathError, UiPathLLMErrorCode
from uipath.platform.attachments import BlobFileAccessInfo
from uipath.platform.errors import EnrichedException
from uipath.platform.pii_detection import (
    PiiDetectionResponse,
    PiiDocumentResult,
    PiiFileResult,
)
from uipath.runtime.errors import UiPathErrorCategory

from tests.agent.multimodal._downloads import (
    STREAM_DOWNLOAD,
    streamed_download,
    streamed_download_base64,
    streamed_download_by_url,
)
from tests.settings import agent_hub_dummy_settings
from uipath_langchain.agent.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
    AgentStartupError,
    AgentStartupErrorCode,
)
from uipath_langchain.agent.multimodal import (
    FileInfo,
    _pdf_render_worker,
    build_file_content_blocks_for,
    normalize_mime_type,
    pdf_images,
)
from uipath_langchain.agent.tools.internal_tools.analyze_files_tool import (
    ANALYZE_FILES_SYSTEM_MESSAGE,
    LLM_CALL_ATTACHMENTS_METADATA_KEY,
    _config_with_llm_call_attachments,
    _is_pii_scope_for_files,
    _llm_call_attachment_ids,
    _resolve_job_attachment_arguments,
    add_files_to_message,
    create_analyze_file_tool,
    resolve_attachments_to_file_infos,
)
from uipath_langchain.chat.attachment_baggage import trace_baggage
from uipath_langchain.chat.chat_model_factory import get_chat_model
from uipath_langchain.guardrails.middlewares._attachments import _tagged_mention


def _make_enriched_404() -> EnrichedException:
    req = httpx.Request(
        "GET", "https://cloud.uipath.com/orchestrator_/odata/Attachments(x)"
    )
    resp = httpx.Response(
        404,
        request=req,
        content=b'{"message":"Attachment not found"}',
        headers={"content-type": "application/json"},
    )
    err = httpx.HTTPStatusError("404", request=req, response=resp)
    enriched = EnrichedException(err)
    enriched.__cause__ = err
    return enriched


def _make_enriched_403_1108() -> EnrichedException:
    req = httpx.Request(
        "GET", "https://cloud.uipath.com/orchestrator_/odata/Attachments(x)"
    )
    resp = httpx.Response(
        403,
        request=req,
        content=(
            b'{"message":"You don\'t have permissions to access this attachment.",'
            b'"errorCode":1108}'
        ),
        headers={"content-type": "application/json"},
    )
    err = httpx.HTTPStatusError("403", request=req, response=resp)
    enriched = EnrichedException(err)
    enriched.__cause__ = err
    return enriched


class MockAttachment(BaseModel):
    """Mock attachment model for testing."""

    model_config = ConfigDict(populate_by_name=True)

    ID: str = Field(alias="ID")
    FullName: str = Field(alias="FullName")
    MimeType: str = Field(alias="MimeType")


class MockBlobInfo(BaseModel):
    """Mock blob info model for testing."""

    uri: str
    name: str
    headers: dict[str, str] = {}


_ATTACHMENT_ARG = {
    "ID": "6f1d2c3b-0a9e-4b8c-9d7e-5f4a3b2c1d0e",
    "FullName": "test.pdf",
    "MimeType": "application/pdf",
}

_TEST_PDF = FileInfo(
    url="https://example.com/file.pdf", name="test.pdf", mime_type="application/pdf"
)


def _synthetic_pdf(page_count: int = 1, size: tuple[int, int] = (720, 360)) -> str:
    with Image.new("RGB", size, "white") as page, io.BytesIO() as output:
        draw = ImageDraw.Draw(page)
        draw.rectangle((0, 0, size[0] // 4, size[1]), fill="red")
        draw.rectangle((size[0] * 3 // 4, 0, size[0], size[1]), fill="blue")
        page.save(
            output,
            "PDF",
            resolution=72.0,
            save_all=True,
            append_images=[page] * (page_count - 1),
        )
        return base64.b64encode(output.getvalue()).decode()


@pytest.fixture(autouse=True)
def _offline_policy_client():
    """Keep the deployed-policy lookup off the network."""
    client = Mock()
    client.automation_ops.get_deployed_policy_async = AsyncMock(return_value=None)
    with patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.UiPath",
        return_value=client,
    ):
        yield client


class TestCreateAnalyzeFileTool:
    """Test cases for create_analyze_file_tool function."""

    @pytest.fixture
    def mock_llm(self):
        """Fixture for mock LLM."""
        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="Analyzed result"))
        llm.model_copy = Mock(return_value=llm)
        return llm

    @pytest.fixture
    def resource_config(self):
        """Fixture for resource configuration."""
        input_schema = {
            "type": "object",
            "properties": {
                "analysisTask": {"type": "string"},
                "attachments": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["analysisTask", "attachments"],
        }
        output_schema = {"type": "object", "properties": {"result": {"type": "string"}}}

        properties = AgentInternalAnalyzeFilesToolProperties(
            tool_type=AgentInternalToolType.ANALYZE_FILES
        )

        return AgentInternalToolResourceConfig(
            name="analyze_files",
            description="Analyze files with AI",
            input_schema=input_schema,
            output_schema=output_schema,
            properties=properties,
        )

    @pytest.mark.parametrize(
        ("mode", "expected"), [(None, "file"), ("native", "file"), ("pages", "image")]
    )
    async def test_configured_pdf_mode(self, resource_config, mock_llm, mode, expected):
        properties = {"toolType": "analyze-attachments"}
        if mode is not None:
            properties["pdfRenderingMode"] = mode
        resource_config.properties = (
            AgentInternalAnalyzeFilesToolProperties.model_validate(properties)
        )
        pdf = _synthetic_pdf()
        with (
            patch(
                "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments",
                AsyncMock(
                    return_value=[FileInfo("https://blob/drawing", "drawing", "")]
                ),
            ),
            patch(STREAM_DOWNLOAD, streamed_download_base64(pdf)),
        ):
            tool = create_analyze_file_tool(resource_config, mock_llm)
            assert tool.coroutine is not None
            await tool.coroutine(analysisTask="Read the drawing", attachments=[])
        message = mock_llm.ainvoke.await_args.args[0][1]
        assert message.content[-1]["type"] == expected
        if expected == "file":
            assert message.content[-1]["base64"] == pdf

    def test_unknown_pdf_mode_from_legacy_sdk_is_a_tool_config_error(
        self, resource_config, mock_llm
    ):
        resource_config.properties = Mock(
            spec_set=["model_extra"], model_extra={"pdfRenderingMode": "bogus"}
        )

        with pytest.raises(AgentStartupError) as exc_info:
            create_analyze_file_tool(resource_config, mock_llm)

        info = exc_info.value.error_info
        assert info.code == AgentStartupError.full_code(
            AgentStartupErrorCode.INVALID_TOOL_CONFIG
        )
        assert info.category == UiPathErrorCategory.USER
        assert "'bogus'" in info.detail

    @pytest.mark.parametrize("model_name", ["gpt-5.4", "gpt-5.6-terra"])
    async def test_pdf_original_detail_with_uipath_openai_responses(
        self, resource_config, monkeypatch, model_name
    ):
        resource_config.properties = (
            AgentInternalAnalyzeFilesToolProperties.model_validate(
                {"toolType": "analyze-attachments", "pdfRenderingMode": "strips"}
            )
        )
        monkeypatch.setenv("UIPATH_LLM_SERVICE", "agenthub")
        with patch.object(
            type(agent_hub_dummy_settings),
            "get_available_models",
            return_value=[
                {
                    "modelName": model_name,
                    "vendor": "OpenAi",
                    "modelFamily": "OpenAi",
                    "apiFlavors": ["OpenAiResponses"],
                    "modelSubscriptionType": "UiPathOwned",
                    "modelDetails": {},
                }
            ],
        ):
            llm = get_chat_model(
                model_name,
                client_settings=agent_hub_dummy_settings,
                vendor_type="openai",
                api_flavor="responses",
            )
        with (
            patch(
                "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments",
                AsyncMock(
                    return_value=[FileInfo("https://blob/drawing", "drawing", "")]
                ),
            ),
            patch(STREAM_DOWNLOAD, streamed_download_base64(_synthetic_pdf())),
            patch.object(
                type(llm),
                "ainvoke",
                AsyncMock(return_value=AIMessage(content="Analyzed result")),
            ) as ainvoke,
        ):
            tool = create_analyze_file_tool(resource_config, llm)
            assert tool.coroutine is not None
            await tool.coroutine(analysisTask="Read the drawing", attachments=[])

        assert isinstance(llm, BaseChatOpenAI)
        assert ainvoke.await_args is not None
        payload = llm._get_request_payload(ainvoke.await_args.args[0])
        images = [
            part
            for part in payload["input"][-1]["content"]
            if part["type"] == "input_image"
        ]
        assert [part["detail"] for part in images] == ["original"] * 5

    async def _invoke_with_llm_error(
        self, resource_config, mock_llm, error, file: FileInfo = _TEST_PDF
    ):
        with (
            patch(
                "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
            ) as mock_resolve_attachments,
            patch(
                "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
            ) as mock_add_files,
            patch(
                "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
            ),
        ):
            mock_resolve_attachments.return_value = [file]
            mock_add_files.return_value = HumanMessage(content="Summarize the document")
            mock_llm.ainvoke.side_effect = error

            tool = create_analyze_file_tool(resource_config, mock_llm)
            assert tool.coroutine is not None
            return await tool.coroutine(
                analysisTask="Summarize the document",
                attachments=[
                    MockAttachment(
                        ID=str(uuid.uuid4()),
                        FullName="test.pdf",
                        MimeType="application/pdf",
                    )
                ],
            )

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    async def test_create_analyze_file_tool_success(
        self,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
        mock_llm,
    ):
        """Test successful creation and execution of analyze file tool."""
        # Setup mocks
        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://example.com/file.pdf",
                name="test.pdf",
                mime_type="application/pdf",
            )
        ]

        # mock add_files_to_message to return a message with files added
        mock_message_with_files = HumanMessage(
            content=[
                {"type": "text", "text": "Summarize the document"},
                {"type": "file", "url": "https://example.com/file.pdf"},
            ]
        )
        mock_add_files.return_value = mock_message_with_files

        mock_wrapper = Mock()
        mock_get_wrapper.return_value = mock_wrapper

        # Create tool
        tool = create_analyze_file_tool(resource_config, mock_llm)

        # Verify tool creation
        assert tool.name == "analyze_files"
        assert tool.description == "Analyze files with AI"
        assert hasattr(tool, "coroutine")

        # Test tool execution
        mock_attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="test.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        result = await tool.coroutine(
            analysisTask="Summarize the document",
            attachments=[mock_attachment],
        )

        # Verify calls
        assert result == {
            "analysis": "Analyzed result",
            "analysisResult": "Analyzed result",
        }
        mock_resolve_attachments.assert_called_once()
        mock_add_files.assert_called_once()
        mock_llm.ainvoke.assert_called_once()

        # Verify add_files_to_message was called correctly
        add_files_call_args = mock_add_files.call_args
        message_arg = add_files_call_args[0][0]
        files_arg = add_files_call_args[0][1]

        assert isinstance(message_arg, HumanMessage)
        assert message_arg.content == "Summarize the document"
        assert len(files_arg) == 1
        assert files_arg[0].url == "https://example.com/file.pdf"

        # Verify llm.ainvoke was called with correct messages
        ainvoke_call_args = mock_llm.ainvoke.call_args
        messages_arg = ainvoke_call_args[0][0]
        assert len(messages_arg) == 2
        assert messages_arg[0].content == ANALYZE_FILES_SYSTEM_MESSAGE
        assert messages_arg[1] == mock_message_with_files

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    async def test_provider_5xx_is_categorized_as_system(
        self,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
        mock_llm,
    ):
        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://example.com/file.pdf",
                name="test.pdf",
                mime_type="application/pdf",
            )
        ]
        mock_add_files.return_value = HumanMessage(content="Summarize the document")
        mock_get_wrapper.return_value = Mock()

        request = httpx.Request("POST", "http://llm-gateway/completions")
        response = httpx.Response(
            500,
            request=request,
            json={
                "error": {
                    "message": (
                        "Exception of type 'System.OutOfMemoryException' was thrown."
                    )
                }
            },
        )
        mock_llm.ainvoke.side_effect = openai.InternalServerError(
            "Internal server error",
            response=response,
            body=response.json(),
        )

        tool = create_analyze_file_tool(resource_config, mock_llm)
        assert tool.coroutine is not None

        with pytest.raises(AgentRuntimeError) as exc_info:
            await tool.coroutine(
                analysisTask="Summarize the document",
                attachments=[
                    MockAttachment(
                        ID=str(uuid.uuid4()),
                        FullName="test.pdf",
                        MimeType="application/pdf",
                    )
                ],
            )

        info = exc_info.value.error_info
        assert info.status == 500
        assert info.category == UiPathErrorCategory.SYSTEM
        assert info.code.endswith(AgentRuntimeErrorCode.HTTP_ERROR.value)
        assert info.title == "LLM provider returned HTTP 500"

    async def test_normalized_provider_5xx_is_categorized_as_system(
        self, resource_config, mock_llm
    ):
        request = httpx.Request("POST", "http://llm-gateway/completions")
        response = httpx.Response(
            500,
            request=request,
            json={"status": 500, "detail": "LLM gateway failed"},
        )
        error = UiPathAPIError.from_response(response)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await self._invoke_with_llm_error(resource_config, mock_llm, error)

        info = exc_info.value.error_info
        assert info.status == 500
        assert info.category == UiPathErrorCategory.SYSTEM

    async def test_unmapped_llm_client_error_propagates_unchanged(
        self, resource_config, mock_llm
    ):
        error = UiPathError(error_code="SOME_OTHER_CODE", detail="unrelated")

        with pytest.raises(UiPathError) as exc_info:
            await self._invoke_with_llm_error(resource_config, mock_llm, error)

        assert exc_info.value is error

    async def test_provider_400_names_the_attached_file(
        self, resource_config, mock_llm
    ):
        request = httpx.Request("POST", "http://llm-gateway/completions")
        response = httpx.Response(
            400,
            request=request,
            json={
                "error": {"message": "media_type: Input should be 'application/pdf'"}
            },
        )
        error = UiPathAPIError.from_response(response)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await self._invoke_with_llm_error(resource_config, mock_llm, error)

        info = exc_info.value.error_info
        assert info.code.endswith(AgentRuntimeErrorCode.FILE_ERROR.value)
        assert info.category == UiPathErrorCategory.USER
        assert "'test.pdf' (application/pdf)" in info.detail
        assert "Bad Request" not in info.detail
        # The file already is a PDF: no advice to convert it to one.
        assert "Convert the file to PDF" not in info.detail
        # Sent natively, so the PDF itself may be the problem.
        assert "password-protected" in info.detail
        assert "pdfRenderingMode" not in info.detail

    async def test_provider_400_names_the_type_the_file_was_sent_as(
        self, resource_config, mock_llm
    ):
        request = httpx.Request("POST", "http://llm-gateway/completions")
        response = httpx.Response(
            400, request=request, json={"error": {"message": "invalid document"}}
        )
        error = UiPathAPIError.from_response(response)
        file = FileInfo(
            url="https://example.com/b.csv",
            name="Budget.csv",
            mime_type="application/vnd.ms-excel",
        )

        with pytest.raises(AgentRuntimeError) as exc_info:
            await self._invoke_with_llm_error(resource_config, mock_llm, error, file)

        detail = exc_info.value.error_info.detail
        assert "'Budget.csv' (text/csv)" in detail
        assert "Convert the file to PDF" in detail

    @staticmethod
    async def _invoke_rendered(
        resource_config,
        mock_llm,
        mode: str,
        error: Exception,
        files: list[FileInfo] | None = None,
    ) -> AgentRuntimeError:
        """Run the tool with PDFs really rendered in ``mode`` and the model raising ``error``."""
        resource_config.properties = (
            AgentInternalAnalyzeFilesToolProperties.model_validate(
                {"toolType": "analyze-attachments", "pdfRenderingMode": mode}
            )
        )
        mock_llm.ainvoke.side_effect = error
        files = files or [FileInfo("https://blob/doc", "doc.pdf", "application/pdf")]
        pdf = base64.b64decode(_synthetic_pdf())

        def download(url: str) -> bytes:
            return pdf if url.endswith("doc") else b"a,b\n1,2\n"

        with (
            patch(
                "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments",
                AsyncMock(return_value=files),
            ),
            patch(STREAM_DOWNLOAD, streamed_download_by_url(download)),
        ):
            tool = create_analyze_file_tool(resource_config, mock_llm)
            assert tool.coroutine is not None
            with pytest.raises(AgentRuntimeError) as exc_info:
                await tool.coroutine(analysisTask="Read the PDF", attachments=[])
        return exc_info.value

    @staticmethod
    def _provider_400(message: str) -> UiPathAPIError:
        request = httpx.Request("POST", "http://llm-gateway/completions")
        return UiPathAPIError.from_response(
            httpx.Response(400, request=request, json={"error": {"message": message}})
        )

    @pytest.mark.parametrize("mode", ["pages", "strips"])
    async def test_provider_400_names_a_rendered_pdf_as_a_pdf_and_advises_native_rendering(
        self, resource_config, mock_llm, mode
    ):
        raised = await self._invoke_rendered(
            resource_config, mock_llm, mode, self._provider_400("invalid image")
        )

        detail = raised.error_info.detail
        assert "'doc.pdf' (application/pdf)" in detail
        assert "image/jpeg" not in detail
        # The file already is a PDF: no advice to convert it to one.
        assert "Convert the file to PDF" not in detail
        # It rendered without error, so it is not damaged: the images are the issue.
        assert "pdfRenderingMode to 'native'" in detail
        assert "password-protected" not in detail

    @pytest.mark.parametrize("mode", ["pages", "strips"])
    async def test_unsupported_type_for_a_rendered_pdf_advises_native_rendering(
        self, resource_config, mock_llm, mode
    ):
        error = UiPathError(
            error_code=UiPathLLMErrorCode.UNSUPPORTED_MIME_TYPE,
            detail="Unsupported MIME type: image/jpeg",
        )

        raised = await self._invoke_rendered(resource_config, mock_llm, mode, error)

        info = raised.error_info
        assert info.code.endswith(AgentRuntimeErrorCode.FILE_ERROR.value)
        assert info.title == "Unsupported file attachment format."
        assert info.detail == (
            "The model does not support the page images rendered from 'doc.pdf' "
            "(application/pdf). Set the Analyze Files tool's pdfRenderingMode to "
            "'native' or use a model that accepts images. Provider detail: "
            "Unsupported MIME type: image/jpeg"
        )

    async def test_provider_400_for_a_rendered_pdf_and_a_csv_keeps_the_generic_advice(
        self, resource_config, mock_llm
    ):
        """Either file may be the one rejected, so the advice is not about images."""
        files = [
            FileInfo("https://blob/doc", "doc.pdf", "application/pdf"),
            FileInfo("https://blob/budget", "Budget.csv", "text/csv"),
        ]

        raised = await self._invoke_rendered(
            resource_config, mock_llm, "pages", self._provider_400("invalid"), files
        )

        detail = raised.error_info.detail
        assert "'doc.pdf' (application/pdf)" in detail
        assert "'Budget.csv' (text/csv)" in detail
        assert "Convert the file to PDF" in detail
        assert "pdfRenderingMode" not in detail

    async def test_centralized_guardrail_block_is_a_guardrail_violation(
        self, resource_config, mock_llm
    ):
        request = httpx.Request("POST", "http://llm-gateway/completions")
        response = httpx.Response(
            400,
            request=request,
            json={
                "message": "Request rejected due to Centralized guardrails "
                "harmful_content: Content safety violations detected: SelfHarm "
                "found with a severity level of 4 >= configured threshold of 2"
            },
            headers={"X-UiPath-LlmGateway-ErrorCode": "3040"},
        )
        error = UiPathAPIError.from_response(response)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await self._invoke_with_llm_error(resource_config, mock_llm, error)

        info = exc_info.value.error_info
        assert info.code.endswith(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
        )
        assert info.category == UiPathErrorCategory.USER
        assert info.detail.endswith("Centralized guardrails harmful_content")
        assert "test.pdf" not in info.detail

    async def test_raw_passthrough_guardrail_block_without_a_code_is_a_violation(
        self, resource_config, mock_llm
    ):
        """The OpenAI passthrough body has ``"code": null`` and no header arrives."""
        request = httpx.Request("POST", "http://llm-gateway/completions")
        response = httpx.Response(
            400,
            request=request,
            json={
                "error": {
                    "message": "Request rejected due to Centralized guardrails "
                    "harmful_content: Content safety violations detected: Violence "
                    "found with a severity level of 4 >= configured threshold of 2 "
                    "(inspected together with the attached file attachment-1-1.png)",
                    "type": None,
                    "code": None,
                    "param": None,
                }
            },
        )
        error = UiPathAPIError.from_response(response)
        file = FileInfo(
            url="https://example.com/t.imgx", name="threat-note.imgx", mime_type=""
        )

        with pytest.raises(AgentRuntimeError) as exc_info:
            await self._invoke_with_llm_error(resource_config, mock_llm, error, file)

        info = exc_info.value.error_info
        assert info.code.endswith(
            AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
        )
        assert info.title == "Guardrail violation"
        assert info.detail.endswith("Centralized guardrails harmful_content")
        assert "attachment-1-1" not in info.detail

    async def test_raw_provider_400_names_the_attached_file(
        self, resource_config, mock_llm
    ):
        """Chat models outside uipath_langchain_client raise the provider SDK's own error carrying the response."""
        request = httpx.Request("POST", "http://llm-gateway/completions")
        response = httpx.Response(
            400, request=request, json={"error": {"message": "invalid document"}}
        )
        error = httpx.HTTPStatusError("Bad Request", request=request, response=response)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await self._invoke_with_llm_error(resource_config, mock_llm, error)

        info = exc_info.value.error_info
        assert info.code.endswith(AgentRuntimeErrorCode.FILE_ERROR.value)
        assert info.title == "The model could not read the attached files"
        assert "'test.pdf' (application/pdf)" in info.detail

    @pytest.mark.parametrize("pdf_only", [True, False])
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.accepts_only_pdf_documents"
    )
    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    async def test_passes_the_models_document_support_to_the_file_blocks(
        self,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        mock_accepts_only_pdf,
        pdf_only,
        resource_config,
        mock_llm,
    ):
        mock_accepts_only_pdf.return_value = pdf_only
        mock_resolve_attachments.return_value = [
            FileInfo(url="https://blob/x", name="Budget.csv", mime_type="text/csv")
        ]
        mock_add_files.return_value = HumanMessage(content="Sum the costs")

        tool = create_analyze_file_tool(resource_config, mock_llm)
        assert tool.coroutine is not None
        await tool.coroutine(
            analysisTask="Sum the costs",
            attachments=[
                MockAttachment(
                    ID=str(uuid.uuid4()), FullName="Budget.csv", MimeType="text/csv"
                )
            ],
        )

        mock_accepts_only_pdf.assert_called_once_with(mock_llm)
        assert mock_add_files.call_args.kwargs == {
            "pdf_only_documents": pdf_only,
            "content_typing": True,
            "pdf_rendering_mode": None,
            "original_detail": False,
        }

    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.accepts_only_pdf_documents",
        return_value=True,
    )
    @patch(STREAM_DOWNLOAD, new=streamed_download(b"a,b\n1,2\n"))
    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    async def test_claude_receives_a_csv_as_a_text_document(
        self,
        mock_resolve_attachments,
        mock_get_wrapper,
        mock_accepts_only_pdf,
        resource_config,
        mock_llm,
    ):
        mock_resolve_attachments.return_value = [
            FileInfo(url="https://blob/x", name="Budget.csv", mime_type="text/csv")
        ]

        tool = create_analyze_file_tool(resource_config, mock_llm)
        assert tool.coroutine is not None
        await tool.coroutine(
            analysisTask="Sum the costs",
            attachments=[
                MockAttachment(
                    ID=str(uuid.uuid4()), FullName="Budget.csv", MimeType="text/csv"
                )
            ],
        )

        sent = mock_llm.ainvoke.call_args[0][0][1]
        assert sent.content[-1] == {
            "type": "document",
            "source": {
                "type": "text",
                "media_type": "text/plain",
                "data": "a,b\n1,2\n",
            },
            "title": "Budget.csv",
        }

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @pytest.mark.parametrize("analysis_task", ["", "  \n"])
    async def test_empty_llm_analysis_task_is_a_tool_error(
        self, mock_get_wrapper, resource_config, mock_llm, analysis_task
    ):
        tool = create_analyze_file_tool(resource_config, mock_llm)

        result = await tool.ainvoke(
            tool_call(
                name=tool.name,
                args={
                    "analysisTask": analysis_task,
                    "attachments": [_ATTACHMENT_ARG],
                },
                id="call-1",
            )
        )

        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert "Argument 'analysisTask' is empty" in result.content
        assert "call the tool again" in result.content
        mock_llm.ainvoke.assert_not_awaited()

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    async def test_unparseable_argument_path_is_ignored_for_empty_analysis_task(
        self, mock_get_wrapper, resource_config, mock_llm
    ):
        resource_config.argument_properties = {
            "$[": AgentToolStaticArgumentProperties(value="", is_sensitive=False)
        }
        tool = create_analyze_file_tool(resource_config, mock_llm)

        result = await tool.ainvoke(
            tool_call(
                name=tool.name,
                args={"analysisTask": "", "attachments": [_ATTACHMENT_ARG]},
                id="call-1",
            )
        )

        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert "Argument 'analysisTask' is empty" in result.content
        mock_llm.ainvoke.assert_not_awaited()

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @pytest.mark.parametrize(
        "path",
        ["$['analysisTask']", "$.analysisTask", '$["analysisTask"]', "analysisTask"],
        ids=["bracket", "dot", "double-quoted", "bare"],
    )
    async def test_empty_configured_analysis_task_is_a_user_error(
        self, mock_get_wrapper, resource_config, mock_llm, path
    ):
        resource_config.argument_properties = {
            path: AgentToolStaticArgumentProperties(value="", is_sensitive=False)
        }
        tool = create_analyze_file_tool(resource_config, mock_llm)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await tool.ainvoke(
                tool_call(
                    name=tool.name,
                    args={"analysisTask": "", "attachments": [_ATTACHMENT_ARG]},
                    id="call-1",
                )
            )

        error = exc_info.value.error_info
        assert error.code.endswith(AgentRuntimeErrorCode.INVALID_INPUT_ARGUMENT.value)
        assert error.category == UiPathErrorCategory.USER
        assert "analyze_files" in error.detail
        mock_llm.ainvoke.assert_not_awaited()

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    async def test_create_analyze_file_tool_missing_attachments(
        self, mock_get_wrapper, resource_config, mock_llm
    ):
        """Test tool execution fails when attachments are missing."""
        mock_wrapper = Mock()
        mock_get_wrapper.return_value = mock_wrapper

        tool = create_analyze_file_tool(resource_config, mock_llm)

        assert tool.coroutine is not None
        with pytest.raises(ValueError, match="Argument 'attachments' is not available"):
            await tool.coroutine(analysisTask="Summarize the document")

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    async def test_create_analyze_file_tool_with_multiple_attachments(
        self,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
        mock_llm,
    ):
        """Test tool execution with multiple attachments."""
        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://example.com/file1.pdf",
                name="doc1.pdf",
                mime_type="application/pdf",
            ),
            FileInfo(
                url="https://example.com/file2.docx",
                name="doc2.docx",
                mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ),
        ]

        # mock add_files_to_message to return a message with multiple files
        mock_message_with_files = HumanMessage(
            content=[
                {"type": "text", "text": "Compare these documents"},
                {"type": "file", "url": "https://example.com/file1.pdf"},
                {"type": "file", "url": "https://example.com/file2.docx"},
            ]
        )
        mock_add_files.return_value = mock_message_with_files

        mock_wrapper = Mock()
        mock_get_wrapper.return_value = mock_wrapper

        # setup llm to return analyzed result
        mock_llm.ainvoke = AsyncMock(
            return_value=AIMessage(content="Multiple files analyzed")
        )

        tool = create_analyze_file_tool(resource_config, mock_llm)

        mock_attachments = [
            MockAttachment(
                ID=str(uuid.uuid4()), FullName="doc1.pdf", MimeType="application/pdf"
            ),
            MockAttachment(
                ID=str(uuid.uuid4()),
                FullName="doc2.docx",
                MimeType="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ),
        ]

        assert tool.coroutine is not None
        result = await tool.coroutine(
            analysisTask="Compare these documents", attachments=mock_attachments
        )

        assert result == {
            "analysis": "Multiple files analyzed",
            "analysisResult": "Multiple files analyzed",
        }
        mock_resolve_attachments.assert_called_once()

        # Verify add_files_to_message received both files
        call_args = mock_add_files.call_args
        files = call_args[0][1]
        assert len(files) == 2

    @pytest.mark.parametrize(
        ("resolved_files", "expected_analysis"),
        [
            (
                [
                    FileInfo(
                        url="https://example.com/file.txt",
                        name="file.txt",
                        mime_type="text/plain",
                    )
                ],
                "Name: John Smith",
            ),
            ([], "No attachments provided to analyze."),
        ],
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    async def test_result_has_the_output_schema_field_and_the_legacy_key(
        self,
        mock_resolve_attachments: AsyncMock,
        mock_add_files: AsyncMock,
        mock_llm: AsyncMock,
        resolved_files: list[FileInfo],
        expected_analysis: str,
    ) -> None:
        """The answer is under every field of the output schema Agent Builder sends, so
        a tool guardrail rule on the output field `analysis` finds it, and still under
        the legacy `analysisResult` key."""
        resource_config = AgentInternalToolResourceConfig(
            name="Analyze Files",
            description="Analyze files with AI",
            input_schema={
                "type": "object",
                "properties": {
                    "attachments": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ID": {"type": "string"},
                                "FullName": {"type": "string"},
                                "MimeType": {"type": "string"},
                            },
                        },
                    },
                    "analysisTask": {"type": "string"},
                },
                "required": ["attachments", "analysisTask"],
            },
            output_schema={
                "type": "object",
                "properties": {"analysis": {"type": "string"}},
                "required": ["analysis"],
            },
            properties=AgentInternalAnalyzeFilesToolProperties(
                tool_type=AgentInternalToolType.ANALYZE_FILES
            ),
        )
        mock_resolve_attachments.return_value = resolved_files
        mock_add_files.return_value = HumanMessage(content="List the details")
        mock_llm.ainvoke = AsyncMock(return_value=AIMessage(content="Name: John Smith"))

        tool = create_analyze_file_tool(resource_config, mock_llm)
        assert tool.coroutine is not None
        result = await tool.coroutine(
            analysisTask="List the details",
            attachments=[
                MockAttachment(
                    ID=str(uuid.uuid4()), FullName="file.txt", MimeType="text/plain"
                )
            ],
        )

        for field in resource_config.output_schema["properties"]:
            assert result[field] == expected_analysis
        assert result["analysisResult"] == expected_analysis


class TestResolveJobAttachmentArguments:
    """Test cases for _resolve_job_attachment_arguments function."""

    @pytest.fixture
    def mock_uipath_client(self):
        """Fixture for mock UiPath client."""
        with patch(
            "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.UiPath"
        ) as mock_client_class:
            mock_client = Mock()
            mock_client_class.return_value = mock_client
            yield mock_client

    async def test_resolve_single_attachment(self, mock_uipath_client):
        """Test resolving a single attachment."""
        attachment_id = uuid.uuid4()
        mock_attachment = MockAttachment(
            ID=str(attachment_id),
            FullName="document.pdf",
            MimeType="application/pdf",
        )

        mock_blob_info = MockBlobInfo(
            uri="https://blob.storage.com/files/document.pdf",
            name="document.pdf",
        )

        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=mock_blob_info
        )

        result = await _resolve_job_attachment_arguments([mock_attachment])

        assert len(result) == 1
        assert result[0].url == "https://blob.storage.com/files/document.pdf"
        assert result[0].name == "document.pdf"
        assert result[0].mime_type == "application/pdf"

        mock_uipath_client.attachments.get_blob_file_access_uri_async.assert_called_once_with(
            key=attachment_id
        )

    async def test_resolved_attachment_keeps_the_download_headers(
        self, mock_uipath_client
    ):
        # The real SDK type, so the test breaks if the SDK drops the field.
        headers = {"Authorization": "Bearer token"}
        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=BlobFileAccessInfo(
                id=uuid.uuid4(),
                uri="https://orchestrator.example/offload",
                name="scan.pdf",
                headers=headers,
            )
        )

        result = await resolve_attachments_to_file_infos(
            [
                MockAttachment(
                    ID=str(uuid.uuid4()),
                    FullName="scan.pdf",
                    MimeType="application/pdf",
                )
            ]
        )

        assert result[0].headers == headers

    async def test_resolve_multiple_attachments(self, mock_uipath_client):
        """Test resolving multiple attachments."""
        attachment_id_1 = uuid.uuid4()
        attachment_id_2 = uuid.uuid4()

        mock_attachments = [
            MockAttachment(
                ID=str(attachment_id_1),
                FullName="doc1.pdf",
                MimeType="application/pdf",
            ),
            MockAttachment(
                ID=str(attachment_id_2),
                FullName="image.png",
                MimeType="image/png",
            ),
        ]

        mock_blob_infos = [
            MockBlobInfo(
                uri="https://blob.storage.com/files/doc1.pdf", name="doc1.pdf"
            ),
            MockBlobInfo(
                uri="https://blob.storage.com/files/image.png", name="image.png"
            ),
        ]

        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            side_effect=mock_blob_infos
        )

        result = await _resolve_job_attachment_arguments(mock_attachments)

        assert len(result) == 2
        assert result[0].url == "https://blob.storage.com/files/doc1.pdf"
        assert result[0].name == "doc1.pdf"
        assert result[0].mime_type == "application/pdf"
        assert result[1].url == "https://blob.storage.com/files/image.png"
        assert result[1].name == "image.png"
        assert result[1].mime_type == "image/png"

        assert (
            mock_uipath_client.attachments.get_blob_file_access_uri_async.call_count
            == 2
        )

    async def test_resolve_attachment_without_id_skips(self, mock_uipath_client):
        """Test that attachments without ID are skipped."""

        class AttachmentWithoutID(BaseModel):
            FullName: str
            MimeType: str

        mock_attachments = [
            AttachmentWithoutID(FullName="doc.pdf", MimeType="application/pdf"),
        ]

        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock()

        result = await _resolve_job_attachment_arguments(mock_attachments)

        assert len(result) == 0
        mock_uipath_client.attachments.get_blob_file_access_uri_async.assert_not_called()

    async def test_resolve_empty_attachments_list(self, mock_uipath_client):
        """Test resolving an empty list of attachments."""
        result = await _resolve_job_attachment_arguments([])

        assert len(result) == 0

    async def test_resolve_attachment_with_missing_mime_type_leaves_it_to_the_extension(
        self, mock_uipath_client
    ):
        """Test resolving attachment with missing MimeType guesses from blob name."""
        attachment_id = uuid.uuid4()

        class AttachmentWithoutMimeType(BaseModel):
            ID: str
            FullName: str

        mock_attachment = AttachmentWithoutMimeType(
            ID=str(attachment_id),
            FullName="document.pdf",
        )

        mock_blob_info = MockBlobInfo(
            uri="https://blob.storage.com/files/document.pdf",
            name="document.pdf",
        )

        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=mock_blob_info
        )

        result = await _resolve_job_attachment_arguments([mock_attachment])

        assert len(result) == 1
        assert result[0].mime_type == ""
        assert normalize_mime_type("", result[0].name) == "application/pdf"

    async def test_resolve_attachment_with_none_mime_type_leaves_it_to_the_extension(
        self, mock_uipath_client
    ):
        """Test that a None MimeType attribute is handled by guessing from filename."""
        attachment_id = uuid.uuid4()

        class AttachmentWithNoneMimeType(BaseModel):
            model_config = ConfigDict(populate_by_name=True)
            ID: str = Field(alias="ID")
            FullName: str = Field(alias="FullName")
            MimeType: str | None = Field(alias="MimeType", default=None)

        mock_attachment = AttachmentWithNoneMimeType(
            ID=str(attachment_id),
            FullName="report.png",
            MimeType=None,
        )

        mock_blob_info = MockBlobInfo(
            uri="https://blob.storage.com/files/report.png",
            name="report.png",
        )

        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=mock_blob_info
        )

        result = await _resolve_job_attachment_arguments([mock_attachment])

        assert len(result) == 1
        assert result[0].mime_type == ""
        assert normalize_mime_type("", result[0].name) == "image/png"

    async def test_resolve_attachment_with_empty_mime_type_leaves_it_to_the_extension(
        self, mock_uipath_client
    ):
        """Test that an empty string MimeType is handled by guessing from filename."""
        attachment_id = uuid.uuid4()

        class AttachmentWithEmptyMimeType(BaseModel):
            model_config = ConfigDict(populate_by_name=True)
            ID: str = Field(alias="ID")
            FullName: str = Field(alias="FullName")
            MimeType: str = Field(alias="MimeType")

        mock_attachment = AttachmentWithEmptyMimeType(
            ID=str(attachment_id),
            FullName="image.jpg",
            MimeType="",
        )

        mock_blob_info = MockBlobInfo(
            uri="https://blob.storage.com/files/image.jpg",
            name="image.jpg",
        )

        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=mock_blob_info
        )

        result = await _resolve_job_attachment_arguments([mock_attachment])

        assert len(result) == 1
        assert result[0].mime_type == ""
        assert normalize_mime_type("", result[0].name) == "image/jpeg"

    async def test_resolved_tiff_with_an_empty_mime_type_is_streamed(
        self, mock_uipath_client, httpx_mock: HTTPXMock
    ):
        from PIL import Image

        buf = io.BytesIO()
        frames = [Image.new("RGB", (2, 2)), Image.new("RGB", (2, 2), "red")]
        frames[0].save(buf, format="TIFF", save_all=True, append_images=frames[1:])
        url = "https://blob.storage.com/files/scan.tif"
        httpx_mock.add_response(url=url, content=buf.getvalue())
        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=MockBlobInfo(uri=url, name="scan.tif")
        )
        attachment = {"ID": str(uuid.uuid4()), "FullName": "scan.tif", "MimeType": ""}

        (file,) = await _resolve_job_attachment_arguments([attachment])
        blocks = await build_file_content_blocks_for(file)

        assert len(httpx_mock.get_requests()) == 1
        assert file.mime_type == ""
        assert [block["mime_type"] for block in blocks] == ["image/png", "image/png"]

    async def test_resolved_bmp_with_an_empty_mime_type_is_sent_as_a_png(
        self, mock_uipath_client, httpx_mock: HTTPXMock
    ):
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(buf, format="BMP")
        url = "https://blob.storage.com/files/photo.bmp"
        httpx_mock.add_response(url=url, content=buf.getvalue())
        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=MockBlobInfo(uri=url, name="photo.bmp")
        )
        attachment = {"ID": str(uuid.uuid4()), "FullName": "photo.bmp", "MimeType": ""}

        (file,) = await _resolve_job_attachment_arguments([attachment])
        blocks = await build_file_content_blocks_for(file)

        assert file.mime_type == ""
        assert [block["mime_type"] for block in blocks] == ["image/png"]
        assert blocks[0]["type"] == "image"

    @pytest.mark.parametrize(
        ("name", "guessed"),
        [("archive.zip", "application/zip"), ("feed.xml", "text/xml")],
    )
    async def test_resolve_attachment_with_no_mime_type_keeps_a_guess_the_extension_lacks(
        self, mock_uipath_client, name, guessed
    ):
        """A guess the extension table would not give is kept as before."""
        mock_attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName=name, MimeType=""
        )
        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=MockBlobInfo(uri=f"https://blob/{name}", name=name)
        )

        with patch(
            "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.mimetypes.guess_type",
            return_value=(guessed, None),
        ):
            result = await _resolve_job_attachment_arguments([mock_attachment])

        assert result[0].mime_type == guessed

    async def test_an_untyped_pdf_that_kept_its_source_name_is_sent_as_pdf(
        self, mock_uipath_client
    ):
        mock_attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="Budget.docx", MimeType=""
        )
        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=MockBlobInfo(uri="https://blob/budget", name="Budget.docx")
        )
        [file] = await _resolve_job_attachment_arguments([mock_attachment])

        with patch(STREAM_DOWNLOAD, streamed_download(b"%PDF-1.7\n%x")):
            await add_files_to_message(HumanMessage(content="t"), [file])

        assert file.sent_mime_type == "application/pdf"

    async def test_resolve_attachment_with_no_mime_type_and_unknown_extension(
        self, mock_uipath_client
    ):
        """Test that unguessable MIME type falls back to empty string."""
        attachment_id = uuid.uuid4()

        class AttachmentWithoutMimeType(BaseModel):
            ID: str
            FullName: str

        mock_attachment = AttachmentWithoutMimeType(
            ID=str(attachment_id),
            FullName="data.xyz123",
        )

        mock_blob_info = MockBlobInfo(
            uri="https://blob.storage.com/files/data.xyz123",
            name="data.xyz123",
        )

        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=mock_blob_info
        )

        result = await _resolve_job_attachment_arguments([mock_attachment])

        assert len(result) == 1
        assert result[0].mime_type == ""

    async def test_resolve_attachment_with_valid_mime_type_uses_it(
        self, mock_uipath_client
    ):
        """Test that a valid MimeType from the attachment is used as-is."""
        attachment_id = uuid.uuid4()

        mock_attachment = MockAttachment(
            ID=str(attachment_id),
            FullName="document.pdf",
            MimeType="application/pdf",
        )

        mock_blob_info = MockBlobInfo(
            uri="https://blob.storage.com/files/document.pdf",
            name="document.pdf",
        )

        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=mock_blob_info
        )

        result = await _resolve_job_attachment_arguments([mock_attachment])

        assert len(result) == 1
        assert result[0].mime_type == "application/pdf"

    async def test_resolve_attachment_with_invalid_uuid_raises(
        self, mock_uipath_client
    ):
        """Test that invalid UUID in ID field raises AgentRuntimeError."""
        mock_attachment = MockAttachment(
            ID="not-a-valid-uuid",
            FullName="document.pdf",
            MimeType="application/pdf",
        )

        with pytest.raises(AgentRuntimeError) as exc_info:
            await _resolve_job_attachment_arguments([mock_attachment])
        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.INVALID_ATTACHMENT_ID
        )
        assert exc_info.value.error_info.category == UiPathErrorCategory.SYSTEM

    async def test_resolve_missing_attachment_raises(self, mock_uipath_client):
        """Test that a 404 from Orchestrator surfaces as a categorized error."""
        mock_attachment = MockAttachment(
            ID="11111111-1111-1111-1111-111111111111",
            FullName="document.pdf",
            MimeType="application/pdf",
        )
        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            side_effect=_make_enriched_404()
        )

        with pytest.raises(AgentRuntimeError) as exc_info:
            await _resolve_job_attachment_arguments([mock_attachment])
        assert exc_info.value.error_info.category == UiPathErrorCategory.SYSTEM
        detail = exc_info.value.error_info.detail
        assert "document.pdf" in detail

    async def test_resolve_attachment_permission_denied_raises(
        self, mock_uipath_client
    ):
        """A 403/1108 from Orchestrator surfaces as a DEPLOYMENT error, not UNKNOWN."""
        mock_attachment = MockAttachment(
            ID="11111111-1111-1111-1111-111111111111",
            FullName="document.pdf",
            MimeType="application/pdf",
        )
        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            side_effect=_make_enriched_403_1108()
        )

        with pytest.raises(AgentRuntimeError) as exc_info:
            await _resolve_job_attachment_arguments([mock_attachment])
        assert exc_info.value.error_info.category == UiPathErrorCategory.DEPLOYMENT
        assert "permissions" in exc_info.value.error_info.detail
        assert "document.pdf" in exc_info.value.error_info.detail

    async def test_resolve_accepts_dict_shaped_attachments(self, mock_uipath_client):
        """The memory file-key path passes plain dicts (model_dump output)."""
        attachment_id = uuid.uuid4()
        attachment = {
            "ID": str(attachment_id),
            "FullName": "invoice.pdf",
            "MimeType": "application/pdf",
        }
        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=MockBlobInfo(
                uri="https://blob.storage.com/files/invoice.pdf", name="invoice.pdf"
            )
        )

        result = await resolve_attachments_to_file_infos([attachment])

        assert len(result) == 1
        assert result[0].url == "https://blob.storage.com/files/invoice.pdf"
        assert result[0].mime_type == "application/pdf"
        mock_uipath_client.attachments.get_blob_file_access_uri_async.assert_called_once_with(
            key=attachment_id
        )

    async def test_resolve_dict_without_id_skips(self, mock_uipath_client):
        """A dict attachment missing the ID key is skipped, not errored."""
        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock()

        result = await resolve_attachments_to_file_infos(
            [{"FullName": "x.pdf", "MimeType": "application/pdf"}]
        )

        assert result == []
        mock_uipath_client.attachments.get_blob_file_access_uri_async.assert_not_called()

    async def test_resolve_attachments_mixed_valid_and_invalid(
        self, mock_uipath_client
    ):
        """Test resolving mix of valid attachments and attachments without IDs."""
        attachment_id = uuid.uuid4()

        class AttachmentWithoutID(BaseModel):
            FullName: str
            MimeType: str

        mock_attachments = [
            MockAttachment(
                ID=str(attachment_id),
                FullName="doc1.pdf",
                MimeType="application/pdf",
            ),
            AttachmentWithoutID(FullName="doc2.pdf", MimeType="application/pdf"),
        ]

        mock_blob_info = MockBlobInfo(
            uri="https://blob.storage.com/files/doc1.pdf",
            name="doc1.pdf",
        )

        mock_uipath_client.attachments.get_blob_file_access_uri_async = AsyncMock(
            return_value=mock_blob_info
        )

        result = await _resolve_job_attachment_arguments(mock_attachments)

        # Only the valid attachment should be resolved
        assert len(result) == 1
        assert result[0].url == "https://blob.storage.com/files/doc1.pdf"
        mock_uipath_client.attachments.get_blob_file_access_uri_async.assert_called_once()


class TestCreateAnalyzeFileToolWithPiiMasking:
    """Integration tests verifying PiiMasker is wired into the tool correctly.

    Unit tests for PiiMasker itself live in test_pii_masker.py; here we assert
    that create_analyze_file_tool invokes it under the expected conditions.
    """

    @pytest.fixture
    def mock_llm(self):
        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="Analyzed result"))
        llm.model_copy = Mock(return_value=llm)
        return llm

    @pytest.fixture
    def resource_config(self):
        input_schema = {
            "type": "object",
            "properties": {
                "analysisTask": {"type": "string"},
                "attachments": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["analysisTask", "attachments"],
        }
        output_schema = {"type": "object", "properties": {"result": {"type": "string"}}}
        properties = AgentInternalAnalyzeFilesToolProperties(
            tool_type=AgentInternalToolType.ANALYZE_FILES
        )
        return AgentInternalToolResourceConfig(
            name="analyze_files",
            description="Analyze files with AI",
            input_schema=input_schema,
            output_schema=output_schema,
            properties=properties,
        )

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.PiiMasker")
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.UiPath")
    async def test_invokes_masker_when_policy_enabled(
        self,
        mock_uipath_cls,
        mock_masker_cls,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
        mock_llm,
    ):
        policy = {
            "data": {
                "container": {"pii-in-flight-agents": True},
                "pii-detection-scope": "Both",
            }
        }
        mock_client = Mock()
        mock_client.automation_ops.get_deployed_policy_async = AsyncMock(
            return_value=policy
        )
        mock_uipath_cls.return_value = mock_client

        mock_masker_cls.is_policy_enabled = Mock(return_value=True)
        masker_instance = Mock()
        masker_instance.apply = AsyncMock(
            return_value=(
                "contact [EMAIL]",
                [
                    FileInfo(
                        url="https://redacted/doc.pdf",
                        name="pii_masked_doc.pdf",
                        mime_type="application/pdf",
                    )
                ],
            )
        )
        masker_instance.rehydrate = Mock(return_value="Sent to john@example.com")
        mock_masker_cls.return_value = masker_instance

        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://orig/doc.pdf",
                name="doc.pdf",
                mime_type="application/pdf",
            )
        ]
        mock_add_files.return_value = HumanMessage(content="contact [EMAIL]")
        mock_llm.ainvoke = AsyncMock(return_value=AIMessage(content="Sent to [EMAIL]"))
        mock_get_wrapper.return_value = Mock()

        tool = create_analyze_file_tool(resource_config, mock_llm)
        attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="doc.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        result = await tool.coroutine(
            analysisTask="contact john@example.com", attachments=[attachment]
        )

        mock_masker_cls.is_policy_enabled.assert_called_once_with(policy)
        mock_masker_cls.assert_called_once_with(mock_client, policy)
        masker_instance.apply.assert_awaited_once()
        masker_instance.rehydrate.assert_called_once_with("Sent to [EMAIL]")

        message_arg, files_arg = mock_add_files.call_args[0]
        assert message_arg.content == "contact [EMAIL]"
        assert files_arg[0].name == "pii_masked_doc.pdf"
        assert mock_add_files.call_args.kwargs["content_typing"] is False

        assert result == {
            "analysis": "Sent to john@example.com",
            "analysisResult": "Sent to john@example.com",
        }

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.PiiMasker")
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.UiPath")
    async def test_skips_masker_when_policy_disabled(
        self,
        mock_uipath_cls,
        mock_masker_cls,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
        mock_llm,
    ):
        mock_client = Mock()
        mock_client.automation_ops.get_deployed_policy_async = AsyncMock(
            return_value={"data": {"container": {"pii-in-flight-agents": False}}}
        )
        mock_uipath_cls.return_value = mock_client
        mock_masker_cls.is_policy_enabled = Mock(return_value=False)

        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://orig/doc.pdf",
                name="doc.pdf",
                mime_type="application/pdf",
            )
        ]
        mock_add_files.return_value = HumanMessage(content="task")
        mock_get_wrapper.return_value = Mock()

        tool = create_analyze_file_tool(resource_config, mock_llm)
        attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="doc.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        await tool.coroutine(analysisTask="task", attachments=[attachment])

        # is_policy_enabled checked, but the class was never instantiated.
        mock_masker_cls.assert_not_called()

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.PiiMasker")
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.UiPath")
    async def test_raises_agent_runtime_error_when_masker_apply_fails(
        self,
        mock_uipath_cls,
        mock_masker_cls,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
        mock_llm,
    ):
        mock_client = Mock()
        mock_client.automation_ops.get_deployed_policy_async = AsyncMock(
            return_value={
                "data": {
                    "container": {"pii-in-flight-agents": True},
                    "pii-detection-scope": "Both",
                }
            }
        )
        mock_uipath_cls.return_value = mock_client

        mock_masker_cls.is_policy_enabled = Mock(return_value=True)
        underlying = RuntimeError("proxy unavailable")
        masker_instance = Mock()
        masker_instance.apply = AsyncMock(side_effect=underlying)
        mock_masker_cls.return_value = masker_instance

        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://orig/doc.pdf",
                name="doc.pdf",
                mime_type="application/pdf",
            )
        ]
        mock_get_wrapper.return_value = Mock()

        tool = create_analyze_file_tool(resource_config, mock_llm)
        attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="doc.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        with pytest.raises(AgentRuntimeError) as exc_info:
            await tool.coroutine(analysisTask="task", attachments=[attachment])

        assert exc_info.value.error_info.code == AgentRuntimeError.full_code(
            AgentRuntimeErrorCode.UNEXPECTED_ERROR
        )
        assert exc_info.value.__cause__ is underlying
        mock_llm.ainvoke.assert_not_called()
        mock_add_files.assert_not_called()

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.PiiMasker")
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.UiPath")
    async def test_propagates_agent_runtime_error_from_masker_unchanged(
        self,
        mock_uipath_cls,
        mock_masker_cls,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
        mock_llm,
    ):
        mock_client = Mock()
        mock_client.automation_ops.get_deployed_policy_async = AsyncMock(
            return_value={
                "data": {
                    "container": {"pii-in-flight-agents": True},
                    "pii-detection-scope": "Files",
                }
            }
        )
        mock_uipath_cls.return_value = mock_client

        mock_masker_cls.is_policy_enabled = Mock(return_value=True)
        unsupported = AgentRuntimeError(
            code=AgentRuntimeErrorCode.FILE_ERROR,
            title="File type not supported by PII masking",
            detail="PII masking cannot scan 'report.xlsx'.",
            category=UiPathErrorCategory.DEPLOYMENT,
        )
        masker_instance = Mock()
        masker_instance.apply = AsyncMock(side_effect=unsupported)
        mock_masker_cls.return_value = masker_instance

        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://orig/report.xlsx",
                name="report.xlsx",
                mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        ]
        mock_get_wrapper.return_value = Mock()

        tool = create_analyze_file_tool(resource_config, mock_llm)
        attachment = MockAttachment(
            ID=str(uuid.uuid4()),
            FullName="report.xlsx",
            MimeType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        assert tool.coroutine is not None
        with pytest.raises(AgentRuntimeError) as exc_info:
            await tool.coroutine(analysisTask="task", attachments=[attachment])

        assert exc_info.value is unsupported
        assert exc_info.value.error_info.category == UiPathErrorCategory.DEPLOYMENT
        mock_llm.ainvoke.assert_not_called()
        mock_add_files.assert_not_called()

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.PiiMasker")
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.UiPath")
    async def test_skips_masker_when_scope_excludes_files(
        self,
        mock_uipath_cls,
        mock_masker_cls,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
        mock_llm,
    ):
        """is_policy_enabled returns True, but scope is Prompts only — masker must be skipped."""
        mock_client = Mock()
        mock_client.automation_ops.get_deployed_policy_async = AsyncMock(
            return_value={
                "data": {
                    "container": {"pii-in-flight-agents": True},
                    "pii-detection-scope": "Prompts",
                }
            }
        )
        mock_uipath_cls.return_value = mock_client
        mock_masker_cls.is_policy_enabled = Mock(return_value=True)

        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://orig/doc.pdf",
                name="doc.pdf",
                mime_type="application/pdf",
            )
        ]
        mock_add_files.return_value = HumanMessage(content="task")
        mock_get_wrapper.return_value = Mock()

        tool = create_analyze_file_tool(resource_config, mock_llm)
        attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="doc.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        await tool.coroutine(analysisTask="task", attachments=[attachment])

        mock_masker_cls.assert_not_called()

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.PiiMasker")
    @patch("uipath_langchain.agent.tools.internal_tools.analyze_files_tool.UiPath")
    async def test_invokes_masker_when_scope_is_files_only(
        self,
        mock_uipath_cls,
        mock_masker_cls,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
        mock_llm,
    ):
        """Scope == 'Files' should be sufficient to enable masking in the files flow."""
        policy = {
            "data": {
                "container": {"pii-in-flight-agents": True},
                "pii-detection-scope": "Files",
            }
        }
        mock_client = Mock()
        mock_client.automation_ops.get_deployed_policy_async = AsyncMock(
            return_value=policy
        )
        mock_uipath_cls.return_value = mock_client

        mock_masker_cls.is_policy_enabled = Mock(return_value=True)
        masker_instance = Mock()
        masker_instance.apply = AsyncMock(
            return_value=(
                "task",
                [
                    FileInfo(
                        url="https://redacted/doc.pdf",
                        name="pii_masked_doc.pdf",
                        mime_type="application/pdf",
                    )
                ],
            )
        )
        masker_instance.rehydrate = Mock(return_value="result")
        mock_masker_cls.return_value = masker_instance

        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://orig/doc.pdf",
                name="doc.pdf",
                mime_type="application/pdf",
            )
        ]
        mock_add_files.return_value = HumanMessage(content="task")
        mock_llm.ainvoke = AsyncMock(return_value=AIMessage(content="result"))
        mock_get_wrapper.return_value = Mock()

        tool = create_analyze_file_tool(resource_config, mock_llm)
        attachment = MockAttachment(
            ID=str(uuid.uuid4()), FullName="doc.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        await tool.coroutine(analysisTask="task", attachments=[attachment])

        mock_masker_cls.assert_called_once_with(mock_client, policy)
        masker_instance.apply.assert_awaited_once()


class TestPiiMaskingRejectsUnlabeledFiles:
    """An unlabeled file is typed by its name for PII detection, as on main."""

    @pytest.mark.parametrize(
        ("name", "content"),
        [
            ("receipt.imgx", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16),
            ("scan.imgx", b"%PDF-1.7\n%x"),
        ],
    )
    async def test_the_service_rejects_it_before_any_model_call(
        self, httpx_mock: HTTPXMock, name: str, content: bytes
    ) -> None:
        request = httpx.Request("POST", "https://cloud/llmopstenant_/api/pii-detection")
        response = httpx.Response(
            400,
            request=request,
            json={
                "code": "OPS0006",
                "errorMessage": "Path: $.files[0].fileType | LineNumber: 0",
            },
        )
        rejection = EnrichedException(
            httpx.HTTPStatusError("400", request=request, response=response)
        )
        client = Mock()
        client.automation_ops.get_deployed_policy_async = AsyncMock(
            return_value={
                "data": {
                    "container": {"pii-in-flight-agents": True},
                    "pii-detection-scope": "Files",
                }
            }
        )
        client.pii_detection.detect_pii_async = AsyncMock(side_effect=rejection)
        llm = AsyncMock()
        llm.model_copy = Mock(return_value=llm)
        resource = AgentInternalToolResourceConfig(
            name="analyze_files",
            description="Analyze files",
            input_schema={
                "type": "object",
                "properties": {
                    "analysisTask": {"type": "string"},
                    "attachments": {"type": "array", "items": {"type": "object"}},
                },
            },
            output_schema={"type": "object", "properties": {}},
            properties=AgentInternalAnalyzeFilesToolProperties(
                tool_type=AgentInternalToolType.ANALYZE_FILES
            ),
        )
        module = "uipath_langchain.agent.tools.internal_tools.analyze_files_tool"
        with (
            patch(f"{module}.UiPath", return_value=client),
            patch(f"{module}.PiiMasker.is_policy_enabled", return_value=True),
            patch(
                f"{module}._resolve_job_attachment_arguments",
                AsyncMock(
                    return_value=[
                        FileInfo(url=f"https://blob/{name}", name=name, mime_type="")
                    ]
                ),
            ),
            patch(STREAM_DOWNLOAD) as stream,
            patch(
                "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
            ),
        ):
            tool = create_analyze_file_tool(resource, llm)
            assert tool.coroutine is not None
            attachments = [
                MockAttachment(ID=str(uuid.uuid4()), FullName=name, MimeType="")
            ]
            with pytest.raises(AgentRuntimeError) as exc_info:
                await tool.coroutine(analysisTask="task", attachments=attachments)

        assert (
            exc_info.value.error_info.title == "File type not supported by PII masking"
        )
        sent = client.pii_detection.detect_pii_async.call_args[0][0]
        assert [f.file_type for f in sent.files] == ["imgx"]
        stream.assert_not_called()
        assert httpx_mock.get_requests() == []
        llm.ainvoke.assert_not_called()


_PDF_BYTES = b"%PDF-1.7\n%x"
_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class TestPiiMaskingTypesFilesAsMain:
    """After PII masking a file is sent with the type the masker used, not its content's."""

    @staticmethod
    async def _sent_parts(
        name: str, data: bytes, *, masking: bool, reply: str, declared: str = ""
    ) -> list[tuple[str, str]]:
        files = {
            "redacted": [
                PiiFileResult(
                    file_name=name, file_url="https://redacted/x", pii_entities=[]
                )
            ],
            "omitted": [
                PiiFileResult(
                    file_name="other.pdf",
                    file_url="https://redacted/o",
                    pii_entities=[],
                )
            ],
        }[reply]
        client = Mock()
        client.automation_ops.get_deployed_policy_async = AsyncMock(
            return_value={
                "data": {
                    "container": {"pii-in-flight-agents": True},
                    "pii-detection-scope": "Files",
                }
            }
        )
        client.pii_detection.detect_pii_async = AsyncMock(
            return_value=PiiDetectionResponse(
                response=[
                    PiiDocumentResult(
                        id="user-prompt",
                        role="user",
                        masked_document="task",
                        initial_document="task",
                        pii_entities=[],
                    )
                ],
                files=files,
            )
        )
        client.jobs.create_attachment_async = AsyncMock(return_value=uuid.uuid4())
        llm = AsyncMock()
        llm.model_copy = Mock(return_value=llm)
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
        resource = AgentInternalToolResourceConfig(
            name="analyze_files",
            description="Analyze files",
            input_schema={
                "type": "object",
                "properties": {
                    "analysisTask": {"type": "string"},
                    "attachments": {"type": "array", "items": {"type": "object"}},
                },
            },
            output_schema={"type": "object", "properties": {}},
            properties=AgentInternalAnalyzeFilesToolProperties(
                tool_type=AgentInternalToolType.ANALYZE_FILES
            ),
        )
        module = "uipath_langchain.agent.tools.internal_tools"
        with (
            patch(f"{module}.analyze_files_tool.UiPath", return_value=client),
            patch(
                f"{module}.analyze_files_tool.PiiMasker.is_policy_enabled",
                return_value=masking,
            ),
            patch(
                f"{module}.analyze_files_tool._resolve_job_attachment_arguments",
                AsyncMock(
                    return_value=[
                        FileInfo(
                            url=f"https://blob/{name}", name=name, mime_type=declared
                        )
                    ]
                ),
            ),
            patch(STREAM_DOWNLOAD, streamed_download(data)),
            patch(
                "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
            ),
        ):
            tool = create_analyze_file_tool(resource, llm)
            assert tool.coroutine is not None
            await tool.coroutine(
                analysisTask="task",
                attachments=[
                    MockAttachment(ID=str(uuid.uuid4()), FullName=name, MimeType="")
                ],
            )
        message = llm.ainvoke.await_args.args[0][-1]
        return [
            (part["type"], part["mime_type"])
            for part in message.content
            if isinstance(part, dict) and part.get("type") != "text"
        ]

    @pytest.mark.parametrize("reply", ["redacted", "omitted"])
    async def test_a_pdf_named_png_is_sent_as_png(self, reply: str) -> None:
        parts = await self._sent_parts(
            "photo.png", _PDF_BYTES, masking=True, reply=reply
        )

        assert parts == [("image", "image/png")]

    @pytest.mark.parametrize("reply", ["redacted", "omitted"])
    async def test_a_pdf_declared_octet_stream_named_png_is_sent_as_png(
        self, reply: str
    ) -> None:
        parts = await self._sent_parts(
            "photo.png",
            _PDF_BYTES,
            masking=True,
            reply=reply,
            declared="application/octet-stream",
        )

        assert parts == [("image", "image/png")]

    @pytest.mark.parametrize("reply", ["redacted", "omitted"])
    @pytest.mark.parametrize(
        ("declared", "data"),
        [
            ("application/octet-stream", _PDF_BYTES),
            ("text/plain", b"hello, world\n"),
        ],
    )
    async def test_a_jpe_file_is_sent_as_the_jpeg_the_masker_scanned(
        self, reply: str, declared: str, data: bytes
    ) -> None:
        parts = await self._sent_parts(
            "x.jpe", data, masking=True, reply=reply, declared=declared
        )

        assert parts == [("image", "image/jpeg")]

    async def test_a_png_named_pdf_is_sent_as_pdf(self) -> None:
        parts = await self._sent_parts(
            "scan.pdf", _PNG_BYTES, masking=True, reply="redacted"
        )

        assert parts == [("file", "application/pdf")]

    async def test_without_masking_the_content_decides(self) -> None:
        parts = await self._sent_parts(
            "photo.png", _PDF_BYTES, masking=False, reply="redacted"
        )

        assert parts == [("file", "application/pdf")]


class TestIsPiiScopeForFiles:
    """Tests for the _is_pii_scope_for_files policy gate."""

    def test_returns_true_when_scope_is_both(self) -> None:
        policy = {"data": {"pii-detection-scope": "Both"}}
        assert _is_pii_scope_for_files(policy) is True

    def test_returns_true_when_scope_is_files(self) -> None:
        policy = {"data": {"pii-detection-scope": "Files"}}
        assert _is_pii_scope_for_files(policy) is True

    def test_returns_false_when_scope_is_prompts(self) -> None:
        policy = {"data": {"pii-detection-scope": "Prompts"}}
        assert _is_pii_scope_for_files(policy) is False

    def test_returns_false_when_scope_missing(self) -> None:
        assert _is_pii_scope_for_files({"data": {}}) is False

    def test_returns_false_when_policy_is_none(self) -> None:
        assert _is_pii_scope_for_files(None) is False

    def test_returns_false_when_policy_is_empty(self) -> None:
        assert _is_pii_scope_for_files({}) is False

    def test_is_case_sensitive(self) -> None:
        """Policy serializes scope as 'Both' / 'Files' — lowercase shouldn't match."""
        assert (
            _is_pii_scope_for_files({"data": {"pii-detection-scope": "both"}}) is False
        )


class TestConfigWithLlmCallAttachments:
    """The attachments payload travels to the llmCall span via langchain config metadata."""

    def test_returns_config_unchanged_when_no_files(self) -> None:
        config: RunnableConfig = {"tags": ["existing"]}
        assert _config_with_llm_call_attachments(config, []) is config

    def test_returns_none_when_input_is_none_and_no_files(self) -> None:
        assert _config_with_llm_call_attachments(None, []) is None

    def test_injects_payload_into_metadata(self) -> None:
        att_id = str(uuid.uuid4())
        files = [
            FileInfo(
                url="https://orig/doc.pdf",
                name="doc.pdf",
                mime_type="application/pdf",
                attachment_id=att_id,
            )
        ]

        new_config = _config_with_llm_call_attachments(None, files)
        assert new_config is not None
        payload = new_config["metadata"][LLM_CALL_ATTACHMENTS_METADATA_KEY]
        attachments = json.loads(payload)
        assert len(attachments) == 1
        assert attachments[0]["id"] == att_id
        assert attachments[0]["fileName"] == "doc.pdf"

    def test_preserves_existing_metadata_keys(self) -> None:
        files = [
            FileInfo(
                url="https://orig/doc.pdf",
                name="doc.pdf",
                mime_type="application/pdf",
                attachment_id=str(uuid.uuid4()),
            )
        ]
        config: RunnableConfig = {"metadata": {"unrelated": "value"}, "tags": ["t"]}

        new_config = _config_with_llm_call_attachments(config, files)
        assert new_config is not None
        assert new_config["metadata"]["unrelated"] == "value"
        assert LLM_CALL_ATTACHMENTS_METADATA_KEY in new_config["metadata"]
        assert new_config["tags"] == ["t"]

    def test_uses_masked_attachment_when_present(self) -> None:
        masked_id = str(uuid.uuid4())
        files = [
            FileInfo(
                url="https://orig/doc.pdf",
                name="doc.pdf",
                mime_type="application/pdf",
                attachment_id=str(uuid.uuid4()),
                masked_attachment_url="https://redacted/doc.pdf",
                masked_attachment_id=masked_id,
            )
        ]

        new_config = _config_with_llm_call_attachments({}, files)
        assert new_config is not None
        payload = new_config["metadata"][LLM_CALL_ATTACHMENTS_METADATA_KEY]
        attachments = json.loads(payload)
        assert attachments[0]["id"] == masked_id
        assert attachments[0]["fileName"] == "pii_masked_doc.pdf"


_PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode()


class TestSentTypeInTracesAndErrors:
    """A file sniffed as an image is described by the type it is sent as."""

    @pytest.fixture
    def mock_llm(self):
        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="Analyzed result"))
        llm.model_copy = Mock(return_value=llm)
        return llm

    @pytest.fixture
    def resource_config(self):
        schema = {
            "type": "object",
            "properties": {
                "analysisTask": {"type": "string"},
                "attachments": {"type": "array", "items": {"type": "object"}},
            },
        }
        return AgentInternalToolResourceConfig(
            name="analyze_files",
            description="Analyze files",
            input_schema=schema,
            output_schema={"type": "object", "properties": {}},
            properties=AgentInternalAnalyzeFilesToolProperties(
                tool_type=AgentInternalToolType.ANALYZE_FILES
            ),
        )

    async def _run(self, resource_config, mock_llm, file: FileInfo):
        with (
            patch(
                "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments",
                AsyncMock(return_value=[file]),
            ),
            patch(STREAM_DOWNLOAD, streamed_download_base64(_PNG_B64)),
            patch(
                "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
            ),
        ):
            tool = create_analyze_file_tool(resource_config, mock_llm)
            assert tool.coroutine is not None
            return await tool.coroutine(
                analysisTask="Summarize",
                attachments=[
                    MockAttachment(
                        ID=str(uuid.uuid4()), FullName=file.name, MimeType=""
                    )
                ],
            )

    @staticmethod
    def _file() -> FileInfo:
        return FileInfo(
            url="https://blob/threat-note.imgx",
            name="threat-note.imgx",
            mime_type="",
            attachment_id=str(uuid.uuid4()),
        )

    async def test_llm_call_attachments_carry_the_sent_type(
        self, resource_config, mock_llm
    ):
        await self._run(resource_config, mock_llm, self._file())

        config = mock_llm.ainvoke.call_args.kwargs["config"]
        payload = json.loads(config["metadata"][LLM_CALL_ATTACHMENTS_METADATA_KEY])
        assert payload[0]["mimeType"] == "image/png"

    async def test_error_names_the_sent_type(self, resource_config, mock_llm):
        response = httpx.Response(
            400,
            request=httpx.Request("POST", "http://llm-gateway/completions"),
            json={"error": {"message": "Invalid image."}},
        )
        mock_llm.ainvoke.side_effect = UiPathAPIError.from_response(response)

        file = self._file()
        with pytest.raises(AgentRuntimeError) as exc_info:
            await self._run(resource_config, mock_llm, file)

        detail = exc_info.value.error_info.detail
        assert "'threat-note.imgx' (image/png)" in detail
        assert "no file type" not in detail

    async def test_add_files_to_message_records_the_sent_type_of_a_masked_copy(
        self,
    ):
        file = FileInfo(
            url="https://blob/r.imgx",
            name="r.imgx",
            mime_type="",
            attachment_id="id-r",
            masked_attachment_url="https://blob/r-masked",
            masked_attachment_id="id-r-masked",
        )
        with patch(STREAM_DOWNLOAD, streamed_download_base64(_PNG_B64)):
            message = await add_files_to_message(HumanMessage(content="t"), [file])

        assert file.sent_mime_type == "image/png"
        assert _llm_call_attachment_ids([file], message) == {
            f"sha256:{hashlib.sha256(base64.b64decode(_PNG_B64)).hexdigest()}": (
                "id-r-masked"
            )
        }


class TestAnalyzeFileToolPassesAttachmentsViaConfig:
    """End-to-end: tool injects attachments metadata into the config given to ainvoke."""

    @pytest.fixture
    def resource_config(self):
        input_schema = {
            "type": "object",
            "properties": {
                "analysisTask": {"type": "string"},
                "attachments": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["analysisTask", "attachments"],
        }
        output_schema = {"type": "object", "properties": {"result": {"type": "string"}}}
        properties = AgentInternalAnalyzeFilesToolProperties(
            tool_type=AgentInternalToolType.ANALYZE_FILES
        )
        return AgentInternalToolResourceConfig(
            name="analyze_files",
            description="Analyze files with AI",
            input_schema=input_schema,
            output_schema=output_schema,
            properties=properties,
        )

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    async def test_ainvoke_called_with_attachments_metadata(
        self,
        mock_resolve_attachments,
        mock_add_files,
        mock_get_wrapper,
        resource_config,
    ) -> None:
        att_id = str(uuid.uuid4())
        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://orig/doc.pdf",
                name="doc.pdf",
                mime_type="application/pdf",
                attachment_id=att_id,
            )
        ]
        mock_add_files.return_value = HumanMessage(content="task")
        mock_get_wrapper.return_value = Mock()

        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="result"))
        llm.model_copy = Mock(return_value=llm)

        tool = create_analyze_file_tool(resource_config, llm)
        attachment = MockAttachment(
            ID=att_id, FullName="doc.pdf", MimeType="application/pdf"
        )

        assert tool.coroutine is not None
        await tool.coroutine(analysisTask="task", attachments=[attachment])

        config_arg = llm.ainvoke.call_args.kwargs["config"]
        assert config_arg is not None
        payload = config_arg["metadata"][LLM_CALL_ATTACHMENTS_METADATA_KEY]
        attachments = json.loads(payload)
        assert attachments[0]["id"] == att_id
        assert attachments[0]["fileName"] == "doc.pdf"

        # Verify TAG_NOSTREAM is set to prevent the internal LLM response
        # from leaking into the conversation stream as a content part.
        assert TAG_NOSTREAM in config_arg["tags"]


_TASK = HumanMessage(content="task")


def _image_part(data: bytes, attachment_id: str | None = None) -> ImageContentBlock:
    block = create_image_block(
        base64=base64.b64encode(data).decode(), mime_type="image/png"
    )
    if attachment_id:
        block["extras"] = {"uipath_sent_attachment_id": attachment_id}
    return block


def _content_key(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


class TestLlmCallAttachmentIds:
    def test_maps_the_sent_filename_to_the_orchestrator_id(self) -> None:
        files = [
            FileInfo(
                url="https://example.com/a",
                name="cv_harmful content.pdf",
                mime_type="application/pdf",
                attachment_id="id-original",
            ),
            FileInfo(
                url="https://example.com/b",
                name="notes.txt",
                mime_type="text/plain",
                attachment_id="id-notes",
                masked_attachment_url="https://example.com/b-masked",
                masked_attachment_id="id-masked",
            ),
        ]

        assert _llm_call_attachment_ids(files, _TASK) == {
            "cv-harmful content-pdf": "id-original",
            "pii-masked-notes-txt": "id-masked",
        }

    def test_leaves_out_files_sent_without_a_filename(self) -> None:
        files = [
            FileInfo(
                url="https://example.com/a",
                name="scan.png",
                mime_type="image/png",
                attachment_id="id-png",
            ),
            FileInfo(
                url="https://example.com/b",
                name="fax.tiff",
                mime_type="image/tiff",
                attachment_id="id-tiff",
            ),
            FileInfo(
                url="https://example.com/c",
                name="photo.jpg",
                mime_type="application/octet-stream",
                attachment_id="id-jpg",
            ),
        ]

        assert _llm_call_attachment_ids(files, _TASK) == {}

    def test_leaves_out_a_filename_two_attachments_are_sent_with(self) -> None:
        files = [
            FileInfo(
                url="https://example.com/a",
                name="report.pdf",
                mime_type="application/pdf",
                attachment_id="id-a",
            ),
            FileInfo(
                url="https://example.com/b",
                name="report_pdf",
                mime_type="application/pdf",
                attachment_id="id-b",
            ),
            FileInfo(
                url="https://example.com/c",
                name="notes.txt",
                mime_type="text/plain",
                attachment_id="id-c",
            ),
            FileInfo(
                url="https://example.com/c",
                name="notes.txt",
                mime_type="text/plain",
                attachment_id="id-c",
            ),
        ]

        assert _llm_call_attachment_ids(files, _TASK) == {"notes-txt": "id-c"}

    def test_leaves_out_files_orchestrator_cannot_serve(self) -> None:
        files = [
            FileInfo(
                url="https://example.com/a", name="a.pdf", mime_type="application/pdf"
            ),
            FileInfo(
                url="https://example.com/b",
                name="b.txt",
                mime_type="text/plain",
                attachment_id="id-b",
                masked_attachment_url="https://example.com/b-masked",
            ),
        ]

        assert _llm_call_attachment_ids(files, _TASK) == {}

    def test_an_image_found_by_its_content_has_no_filename_key(self) -> None:
        files = [
            FileInfo(
                url="https://example.com/receipt",
                name="receipt.imgx",
                mime_type="",
                attachment_id="id-image",
                sent_mime_type="image/png",
            ),
            FileInfo(
                url="https://example.com/notes",
                name="receipt-imgx",
                mime_type="text/plain",
                attachment_id="id-notes",
            ),
        ]
        message = HumanMessage(
            content_blocks=[
                {"type": "text", "text": "task"},
                _image_part(b"receipt", "id-image"),
            ]
        )

        assert _llm_call_attachment_ids(files, message) == {
            "receipt-imgx": "id-notes",
            _content_key(b"receipt"): "id-image",
        }

    def test_keys_each_image_part_by_the_sha256_of_its_bytes(self) -> None:
        message = HumanMessage(
            content_blocks=[
                {"type": "text", "text": "task"},
                _image_part(b"scan", "id-scan"),
                _image_part(b"page 1", "id-fax"),
                _image_part(b"page 2", "id-fax"),
                _image_part(b"no attachment"),
            ]
        )

        assert _llm_call_attachment_ids([], message) == {
            _content_key(b"scan"): "id-scan",
            _content_key(b"page 1"): "id-fax",
            _content_key(b"page 2"): "id-fax",
        }

    def test_leaves_out_bytes_two_attachments_are_sent_with(self) -> None:
        message = HumanMessage(
            content_blocks=[
                _image_part(b"same", "id-a"),
                _image_part(b"same", "id-b"),
                _image_part(b"other", "id-c"),
            ]
        )

        assert _llm_call_attachment_ids([], message) == {_content_key(b"other"): "id-c"}

    def test_lists_at_most_ten_image_parts(self) -> None:
        message = HumanMessage(
            content_blocks=[_image_part(bytes([i]), f"id-{i}") for i in range(12)]
        )

        assert list(_llm_call_attachment_ids([], message).values()) == [
            f"id-{i}" for i in range(10)
        ]

    def test_leaves_out_bytes_a_part_past_the_cap_shares_with_another_attachment(
        self,
    ) -> None:
        pages = [_image_part(bytes([i]), "id-fax") for i in range(10)]
        message = HumanMessage(
            content_blocks=[*pages, _image_part(bytes([0]), "id-scan")]
        )

        linked = _llm_call_attachment_ids([], message)

        assert _content_key(bytes([0])) not in linked
        assert len(linked) == 9

    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.build_file_content_blocks_for"
    )
    async def test_names_the_attachment_each_sent_image_part_came_from(
        self, mock_build
    ) -> None:
        blocks = {
            "https://example.com/scan": [_image_part(b"scan")],
            "https://example.com/fax": [_image_part(b"page 1"), _image_part(b"page 2")],
            "https://example.com/badge-masked": [_image_part(b"masked badge")],
            "https://example.com/local": [_image_part(b"local")],
            "https://example.com/doc": [
                create_file_block(
                    base64=base64.b64encode(b"%PDF").decode(),
                    mime_type="application/pdf",
                    filename="doc-pdf",
                )
            ],
        }
        mock_build.side_effect = lambda file, **_: blocks[file.url]
        files = [
            FileInfo(
                url="https://example.com/scan",
                name="scan.png",
                mime_type="image/png",
                attachment_id="id-scan",
            ),
            FileInfo(
                url="https://example.com/fax",
                name="fax.tiff",
                mime_type="image/tiff",
                attachment_id="id-fax",
            ),
            FileInfo(
                url="https://example.com/badge",
                name="badge.png",
                mime_type="image/png",
                attachment_id="id-badge",
                masked_attachment_url="https://example.com/badge-masked",
                masked_attachment_id="id-badge-masked",
            ),
            FileInfo(
                url="https://example.com/local", name="local.png", mime_type="image/png"
            ),
            FileInfo(
                url="https://example.com/doc",
                name="doc.pdf",
                mime_type="application/pdf",
                attachment_id="id-doc",
            ),
        ]

        message = await add_files_to_message(HumanMessage(content="task"), files)

        assert _llm_call_attachment_ids(files, message) == {
            "doc-pdf": "id-doc",
            _content_key(b"scan"): "id-scan",
            _content_key(b"page 1"): "id-fax",
            _content_key(b"page 2"): "id-fax",
            _content_key(b"masked badge"): "id-badge-masked",
        }

    @patch(
        "uipath_langchain.agent.wrappers.job_attachment_wrapper.get_job_attachment_wrapper"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message"
    )
    @patch(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool._resolve_job_attachment_arguments"
    )
    async def test_the_llm_call_carries_the_attachment_ids_in_its_trace_baggage(
        self, mock_resolve_attachments, mock_add_files, mock_get_wrapper
    ) -> None:
        mock_resolve_attachments.return_value = [
            FileInfo(
                url="https://example.com/file.pdf",
                name="test.pdf",
                mime_type="application/pdf",
                attachment_id="id-test",
            )
        ]
        mock_add_files.return_value = HumanMessage(content="Summarize")
        seen: list[list[str]] = []

        async def _ainvoke(*_args, **_kwargs):
            seen.append(trace_baggage("source=agents"))
            return AIMessage(content="ok")

        llm = AsyncMock()
        llm.ainvoke = AsyncMock(side_effect=_ainvoke)
        llm.model_copy = Mock(return_value=llm)
        properties = AgentInternalAnalyzeFilesToolProperties(
            tool_type=AgentInternalToolType.ANALYZE_FILES
        )
        tool = create_analyze_file_tool(
            AgentInternalToolResourceConfig(
                name="analyze_files",
                description="Analyze files with AI",
                input_schema={
                    "type": "object",
                    "properties": {
                        "analysisTask": {"type": "string"},
                        "attachments": {"type": "array", "items": {"type": "object"}},
                    },
                    "required": ["analysisTask", "attachments"],
                },
                output_schema={
                    "type": "object",
                    "properties": {"result": {"type": "string"}},
                },
                properties=properties,
            ),
            llm,
        )

        assert tool.coroutine is not None
        await tool.coroutine(
            analysisTask="Summarize",
            attachments=[
                MockAttachment(
                    ID=str(uuid.uuid4()),
                    FullName="test.pdf",
                    MimeType="application/pdf",
                )
            ],
        )

        assert len(seen) == 1
        assert len(seen[0]) == 2
        assert seen[0][1].startswith("attachmentIds=")
        assert trace_baggage("source=agents") == ["source=agents"]


@pytest.mark.parametrize("original_detail", [False, True])
async def test_pdf_strips_preserve_masked_source_and_orientation(original_detail):
    source_pdf = _synthetic_pdf()
    file = FileInfo(
        "https://blob/drawing.pdf",
        "drawing.pdf",
        "application/pdf",
        attachment_id=str(uuid.uuid4()),
        masked_attachment_url="https://blob/masked",
        masked_attachment_id=str(uuid.uuid4()),
    )
    photo = FileInfo("https://blob/photo.png", "photo.png", "image/png")
    downloads = {
        file.masked_attachment_url: base64.b64decode(source_pdf),
        photo.url: base64.b64decode(_PNG_B64),
    }
    with patch(
        STREAM_DOWNLOAD, streamed_download_by_url(downloads.__getitem__)
    ) as download:
        message = await add_files_to_message(
            HumanMessage(content="Read the drawing"),
            [file, photo],
            content_typing=False,
            pdf_rendering_mode="strips",
            original_detail=original_detail,
        )

    assert [call.args[0] for call in download.call_args_list] == [
        file.masked_attachment_url,
        photo.url,
    ]
    content = cast(list[dict[str, Any]], message.content)
    images = content[2:-1:2]
    assert len(images) == 5
    assert content[-1]["base64"] == _PNG_B64
    pixels = []
    sizes = []
    for part in images:
        assert _tagged_mention(part) == {
            "ID": file.masked_attachment_id,
            "FullName": "pii_masked_drawing.pdf",
            "MimeType": "application/pdf",
        }
        data = (
            part["image_url"]["url"].partition(",")[2]
            if original_detail
            else part["base64"]
        )
        with Image.open(io.BytesIO(base64.b64decode(data))) as image:
            assert image.format == "JPEG"
            sizes.append(image.size)
            pixel = image.getpixel((image.width // 2, image.height // 2))
            assert isinstance(pixel, tuple)
            pixels.append(pixel)

    assert sizes == [(1200, 600), *[(423, 750)] * 4]
    assert pixels[1][0] > 230
    assert pixels[1][2] < 20
    assert pixels[-1][0] < 20
    assert pixels[-1][2] > 230
    assert file.sent_mime_type == "image/jpeg"
    assert (
        list(_llm_call_attachment_ids([file, photo], message).values())
        == [file.masked_attachment_id] * 5
    )
    config = _config_with_llm_call_attachments(None, [file])
    assert config is not None
    attachments = json.loads(config["metadata"][LLM_CALL_ATTACHMENTS_METADATA_KEY])
    assert attachments[0]["id"] == file.masked_attachment_id
    assert attachments[0]["mimeType"] == "application/pdf"

    if original_detail:
        model = ChatOpenAI(model="gpt-5.4", api_key="unused", use_responses_api=True)
        payload = model._get_request_payload([message])
        input_images = [
            part
            for part in payload["input"][0]["content"]
            if part["type"] == "input_image"
        ]
        assert [part.get("detail") for part in input_images] == ["original"] * 5 + [
            None
        ]
        assert all("extras" not in part for part in input_images)


async def test_pdf_strip_limit_applies_across_attachments():
    pdf = _synthetic_pdf(page_count=3, size=(72, 36))
    files = [
        FileInfo("https://blob/first.pdf", "first.pdf", "application/pdf"),
        FileInfo("https://blob/second.pdf", "second.pdf", "application/pdf"),
    ]
    with (
        patch(STREAM_DOWNLOAD, streamed_download_base64(pdf)),
        pytest.raises(AgentRuntimeError) as error,
    ):
        await add_files_to_message(
            HumanMessage(content="Read the drawings"),
            files,
            pdf_rendering_mode="strips",
        )

    assert error.value.error_info.title == "PDF rendering limit exceeded"
    assert "Select native PDF or split the PDFs." in error.value.error_info.detail


async def test_bad_pdf_reports_file_error(caplog):
    file = FileInfo("https://blob/bad.pdf", "bad.pdf", "application/pdf")
    with (
        patch(STREAM_DOWNLOAD, streamed_download(b"invalid PDF")),
        caplog.at_level(logging.WARNING, logger="uipath"),
        pytest.raises(AgentRuntimeError) as error,
    ):
        await add_files_to_message(
            HumanMessage(content="Read it"), [file], pdf_rendering_mode="pages"
        )

    assert error.value.error_info.title == "PDF could not be rendered"
    assert "bad.pdf" in error.value.error_info.detail
    assert error.value.error_info.category == UiPathErrorCategory.USER
    status = _pdf_render_worker._BAD_PDF_EXIT_STATUS
    assert f"exited with status {status}: PdfiumError: " in caplog.text
    assert "bad.pdf" not in caplog.text
    assert "invalid PDF" not in caplog.text


def _blank_pdf(width: float, height: float, page_count: int = 1) -> str:
    with PdfDocument.new() as document, io.BytesIO() as data:
        for _ in range(page_count):
            document.new_page(width, height).close()
        document.save(data)
        return base64.b64encode(data.getbuffer()).decode()


@pytest.mark.parametrize(
    ("mode", "size", "expected"),
    [
        ("pages", (3370, 2384), [(7021, 4967)]),
        (
            "strips",
            (841 * 72 / 25.4, 1189 * 72 / 25.4),
            [(849, 1200), *[(1400, 7022)] * 4],
        ),
    ],
)
async def test_large_pdf_render_sizes(mode, size, expected):
    blocks = await pdf_images.render_pdf_images(
        _blank_pdf(*size),
        "drawing.pdf",
        mode,
        pdf_images.PdfRenderBudget(),
        tags={},
        original_detail=False,
    )
    sizes = []
    for block in cast(list[dict[str, Any]], blocks[1::2]):
        with Image.open(io.BytesIO(base64.b64decode(block["base64"]))) as image:
            sizes.append(image.size)
    assert sizes == expected


@pytest.mark.parametrize(
    ("mode", "size", "pixels", "error"),
    [
        ("pages", (3370, 2384), 32_000_000, "total pixel limit"),
        ("pages", (3370, 3370), 100_000_000, "Try page strips"),
        ("strips", (6000, 2500), 100_000_000, "supported dimensions"),
    ],
)
async def test_large_pdf_render_limits(mode, size, pixels, error):
    pdf = _blank_pdf(*size)
    with pytest.raises(AgentRuntimeError) as failure:
        await pdf_images.render_pdf_images(
            pdf,
            "drawing.pdf",
            mode,
            pdf_images.PdfRenderBudget(pixels=pixels),
            tags={},
            original_detail=False,
        )
    assert error in failure.value.error_info.detail


@pytest.mark.parametrize("cancel", [True, False])
async def test_pdf_worker_terminated_after_cancellation_or_timeout(
    monkeypatch, tmp_path, cancel
):
    worker = tmp_path / "hang.py"
    worker.write_text("import time\ntime.sleep(60)\n")
    process_started = asyncio.Event()
    real_spawn = asyncio.create_subprocess_exec
    processes = []

    async def capture_process(*args, **kwargs):
        process = await real_spawn(*args, **kwargs)
        processes.append(process)
        process_started.set()
        return process

    async def render(seconds: float = 30):
        return await pdf_images.render_pdf_images(
            _blank_pdf(72, 72),
            "drawing.pdf",
            "pages",
            pdf_images.PdfRenderBudget(seconds=seconds),
            tags={},
            original_detail=False,
        )

    with monkeypatch.context() as monkey:
        monkey.setattr(pdf_images, "_RENDER_WORKER", worker)
        monkey.setattr(asyncio, "create_subprocess_exec", capture_process)
        task = asyncio.create_task(render(seconds=1))
        await asyncio.wait_for(process_started.wait(), timeout=5)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(AgentRuntimeError) as failure:
                await task
            assert "PDF rendering timed out" in failure.value.error_info.detail

    assert processes[0].returncode is not None
    assert len(await render()) == 2


def _worker_rendering_with(tmp_path, render_body: str):
    """Write a script that runs the real worker's main() with _render_pdf replaced.

    The replacement runs inside the worker process, after main() has set its limits.
    """
    script = tmp_path / "worker.py"
    script.write_text(
        "import resource, sys\n"
        f"sys.path.insert(0, {str(pdf_images._RENDER_WORKER.parent)!r})\n"
        "import _pdf_render_worker as worker\n"
        "def render(*args):\n"
        f"    {render_body}\n"
        "worker._render_pdf = render\n"
        "sys.exit(worker.main())\n"
    )
    return script


@pytest.mark.skipif(
    sys.platform != "linux", reason="RLIMIT_AS is enforced only on Linux"
)
async def test_pdf_worker_limits_its_memory(monkeypatch, tmp_path):
    # The worker reports its own address-space limits in place of the budget.
    worker = _worker_rendering_with(
        tmp_path, "return (*resource.getrlimit(resource.RLIMIT_AS), 0, [])"
    )
    monkeypatch.setattr(pdf_images, "_RENDER_WORKER", worker)
    budget = pdf_images.PdfRenderBudget()

    await pdf_images.render_pdf_images(
        _blank_pdf(72, 72),
        "drawing.pdf",
        "pages",
        budget,
        tags={},
        original_detail=False,
    )

    limit = _pdf_render_worker._MAX_MEMORY_BYTES
    assert 0 < budget.images <= limit
    assert 0 < budget.pixels <= limit


@pytest.mark.skipif(
    sys.platform != "linux", reason="RLIMIT_AS is enforced only on Linux"
)
def test_pdf_worker_reports_a_bad_pdf_when_out_of_memory(tmp_path):
    worker = _worker_rendering_with(
        tmp_path, "bytearray(4 * 1024**3)\n    return 0, 0, 0, []"
    )
    # Spawned like pdf_images does; lowering the hard limit cannot be undone here.
    result = subprocess.run(
        [sys.executable, "-I", str(worker), "pages", "20", "100000000", "20971520"],
        input=_blank_pdf(72, 72).encode(),
        capture_output=True,
        timeout=60,
    )

    assert result.returncode == _pdf_render_worker._BAD_PDF_EXIT_STATUS
    assert result.stdout == b""
    # main() handled the MemoryError itself: no traceback.
    assert result.stderr.strip() == b"MemoryError:"


async def test_pdf_render_source_size_limit():
    with pytest.raises(AgentRuntimeError) as failure:
        await pdf_images.render_pdf_images(
            _blank_pdf(72, 72),
            "drawing.pdf",
            "pages",
            pdf_images.PdfRenderBudget(source_bytes=1),
            tags={},
            original_detail=False,
        )
    assert failure.value.error_info.title == "PDF rendering limit exceeded"
    assert "30 MiB" in failure.value.error_info.detail


async def _render_blank_page(
    budget: pdf_images.PdfRenderBudget | None = None,
) -> list[Any]:
    return await pdf_images.render_pdf_images(
        _blank_pdf(72, 72),
        "drawing.pdf",
        "pages",
        budget or pdf_images.PdfRenderBudget(),
        tags={},
        original_detail=False,
    )


def _stub_worker(
    monkeypatch, *, seconds: float = 0, status: int = 0, stderr: bytes = b""
) -> None:
    """Replace the worker process with one that takes ``seconds`` and renders nothing."""

    async def render(*args):
        await asyncio.sleep(seconds)
        return status, b"[19, 1, 1, []]", stderr

    monkeypatch.setattr(pdf_images, "_render_in_subprocess", render)


def _taken_render_slot(monkeypatch) -> BoundedSemaphore:
    slot = BoundedSemaphore(1)
    slot.acquire()
    monkeypatch.setattr(pdf_images, "_RENDER_SLOT", slot)
    return slot


async def _add_two_pdfs(
    monkeypatch, *, render_limit: float, second_download: float = 0
) -> None:
    monkeypatch.setattr(
        "uipath_langchain.agent.tools.internal_tools.analyze_files_tool.PdfRenderBudget",
        partial(pdf_images.PdfRenderBudget, seconds=render_limit),
    )
    download = streamed_download_base64(_blank_pdf(72, 72))

    @asynccontextmanager
    async def delayed_download(url, *args, **kwargs):
        if url.endswith("/b.pdf"):
            await asyncio.sleep(second_download)
        async with download(url, *args, **kwargs) as response:
            yield response

    with patch(STREAM_DOWNLOAD, delayed_download):
        await add_files_to_message(
            HumanMessage(content="Read them"),
            [
                FileInfo(f"https://blob/{name}", name, "application/pdf")
                for name in ("a.pdf", "b.pdf")
            ],
            pdf_rendering_mode="pages",
        )


async def test_pdf_render_limit_excludes_downloads(monkeypatch):
    _stub_worker(monkeypatch)

    await _add_two_pdfs(monkeypatch, render_limit=0.5, second_download=0.7)


async def test_pdf_render_limit_is_shared_by_the_files(monkeypatch):
    _stub_worker(monkeypatch, seconds=0.6)
    with pytest.raises(AgentRuntimeError) as failure:
        await _add_two_pdfs(monkeypatch, render_limit=1)

    assert "'b.pdf': PDF rendering timed out" in failure.value.error_info.detail


async def test_concurrent_pdf_renders_wait_for_their_turn():
    results = await asyncio.gather(*(_render_blank_page() for _ in range(6)))

    assert [len(blocks) for blocks in results] == [2] * 6


async def test_waiting_for_the_pdf_render_slot_is_not_rendering(monkeypatch):
    slot = _taken_render_slot(monkeypatch)
    _stub_worker(monkeypatch)
    budget = pdf_images.PdfRenderBudget(seconds=0.3)
    asyncio.get_running_loop().call_later(0.5, slot.release)

    await _render_blank_page(budget)

    assert budget.seconds > 0
    assert budget.wait_seconds < 29.6
    # Released again by the render that waited for it.
    assert slot.acquire(blocking=False)


async def test_free_pdf_render_slot_is_taken_without_wait_time_left(monkeypatch):
    _stub_worker(monkeypatch)

    assert await _render_blank_page(pdf_images.PdfRenderBudget(wait_seconds=-1)) == []


@pytest.mark.parametrize("cancel", [True, False])
async def test_pdf_render_slot_that_stays_taken(monkeypatch, cancel):
    slot = _taken_render_slot(monkeypatch)
    if cancel:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(_render_blank_page(), timeout=0.1)
    else:
        with pytest.raises(AgentRuntimeError) as failure:
            await _render_blank_page(pdf_images.PdfRenderBudget(wait_seconds=0.1))
        assert failure.value.error_info.title == "PDF rendering is busy"
        assert failure.value.error_info.category == UiPathErrorCategory.SYSTEM

    # The render that holds the slot still holds it.
    assert not slot.acquire(blocking=False)


async def test_pdf_renderer_that_cannot_start(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing"))
    with pytest.raises(AgentRuntimeError) as failure:
        await pdf_images.render_pdf_images(
            _blank_pdf(72, 72),
            "drawing.pdf",
            "pages",
            pdf_images.PdfRenderBudget(),
            tags={},
            original_detail=False,
        )
    assert failure.value.error_info.title == "PDF renderer could not start"
    assert "drawing.pdf" in failure.value.error_info.detail


async def test_pdf_renderer_with_a_missing_worker_script(monkeypatch, tmp_path):
    # The interpreter exits with 2 and no output when it cannot open the script.
    monkeypatch.setattr(pdf_images, "_RENDER_WORKER", tmp_path / "missing.py")
    pdf = _blank_pdf(72, 72)
    with pytest.raises(AgentRuntimeError) as failure:
        await pdf_images.render_pdf_images(
            pdf,
            "drawing.pdf",
            "pages",
            pdf_images.PdfRenderBudget(),
            tags={},
            original_detail=False,
        )
    assert failure.value.error_info.title == "PDF renderer could not start"
    assert failure.value.error_info.category == UiPathErrorCategory.SYSTEM


async def test_pdf_renderer_that_cannot_import_pypdfium2(monkeypatch, tmp_path, caplog):
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import runpy, sys\n"
        "sys.modules['pypdfium2'] = None\n"
        f"runpy.run_path({str(pdf_images._RENDER_WORKER)!r}, run_name='__main__')\n"
    )
    monkeypatch.setattr(pdf_images, "_RENDER_WORKER", worker)
    with (
        caplog.at_level(logging.WARNING, logger="uipath"),
        pytest.raises(AgentRuntimeError) as failure,
    ):
        await _render_blank_page()

    assert failure.value.error_info.title == "PDF renderer could not start"
    assert failure.value.error_info.category == UiPathErrorCategory.SYSTEM
    assert "exited with status 1: " in caplog.text
    assert "import of pypdfium2 halted" in caplog.text


async def test_crashed_pdf_worker_logs_the_end_of_stderr(monkeypatch, caplog):
    _stub_worker(
        monkeypatch, status=-11, stderr=b"start" + b"\xff" * 5000 + b"the cause\n"
    )
    with (
        caplog.at_level(logging.WARNING, logger="uipath"),
        pytest.raises(AgentRuntimeError) as failure,
    ):
        await _render_blank_page()

    assert failure.value.error_info.title == "PDF could not be rendered"
    assert failure.value.error_info.category == UiPathErrorCategory.USER
    (message,) = caplog.messages
    assert message.startswith("PDF render worker exited with status -11: ")
    assert message.endswith("the cause")
    assert "start" not in message.removeprefix("PDF render worker")
    assert len(message) < 2100


def _run_worker(monkeypatch, capsys, data: str, *args: object) -> tuple[int, str]:
    """Run the render worker in this process, without its memory limit."""
    monkeypatch.setattr(_pdf_render_worker, "_limit_memory", lambda: None)
    monkeypatch.setattr(sys, "argv", ["worker", *map(str, args)])
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data.encode())))
    status = _pdf_render_worker.main()
    return status, capsys.readouterr().out


@pytest.mark.parametrize(
    ("mode", "images", "rendered"), [("pages", 19, 1), ("strips", 15, 5)]
)
def test_pdf_worker_renders(monkeypatch, capsys, mode, images, rendered):
    status, output = _run_worker(
        monkeypatch, capsys, _blank_pdf(72, 36), mode, 20, 100_000_000, 20 * 1024**2
    )

    assert status == 0
    remaining_images, pixels, jpeg_bytes, labelled = json.loads(output)
    assert remaining_images == images
    assert 0 < pixels < 100_000_000
    assert 0 < jpeg_bytes < 20 * 1024**2
    assert len(labelled) == rendered
    assert labelled[0][0] == ("page 1" if mode == "pages" else "page 1 overview")


@pytest.mark.parametrize(
    ("page", "args", "error"),
    [
        ((72, 36), ("pages", 20, 100_000_000, 1), "20 MiB"),
        (
            (72, 36, 5),
            ("strips", 20, 100_000_000, 20 * 1024**2),
            "more than 20 images",
        ),
        ((3370, 2384), ("pages", 20, 1, 20 * 1024**2), "total pixel limit"),
        ((3370, 3370), ("pages", 20, 100_000_000, 1), "Try page strips"),
        (
            (6000, 2500),
            ("strips", 20, 100_000_000, 20 * 1024**2),
            "supported dimensions",
        ),
    ],
)
def test_pdf_worker_render_limits(monkeypatch, capsys, page, args, error):
    status, output = _run_worker(monkeypatch, capsys, _blank_pdf(*page), *args)

    assert status == pdf_images._LIMIT_EXIT_STATUS
    assert status == _pdf_render_worker._LIMIT_EXIT_STATUS
    assert error in output


def test_pdf_worker_out_of_memory_is_a_bad_pdf(monkeypatch, capsys):
    def render(*args):
        raise MemoryError

    monkeypatch.setattr(_pdf_render_worker, "_render_pdf", render)
    status, output = _run_worker(
        monkeypatch, capsys, _blank_pdf(72, 72), "pages", 20, 100_000_000, 20 * 1024**2
    )

    assert status == _pdf_render_worker._BAD_PDF_EXIT_STATUS
    assert output == ""


@pytest.mark.parametrize(
    "data",
    [base64.b64encode(b"nope").decode(), "not base64!"],
    ids=["not a PDF", "not base64"],
)
def test_pdf_worker_rejects_bad_input(monkeypatch, capsys, data):
    status, output = _run_worker(
        monkeypatch, capsys, data, "pages", 20, 100_000_000, 20 * 1024**2
    )

    assert status == _pdf_render_worker._BAD_PDF_EXIT_STATUS
    assert output == ""


@pytest.mark.parametrize("failure", [None, ValueError("not supported")])
def test_pdf_worker_memory_limit_is_best_effort(monkeypatch, failure):
    resource = pytest.importorskip("resource")
    calls = []

    def setrlimit(limit, values):
        calls.append((limit, values))
        if failure is not None:
            raise failure

    unlimited = (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
    monkeypatch.setattr(resource, "getrlimit", lambda limit: unlimited)
    monkeypatch.setattr(resource, "setrlimit", setrlimit)
    _pdf_render_worker._limit_memory()

    limit = _pdf_render_worker._MAX_MEMORY_BYTES
    assert calls == [(resource.RLIMIT_AS, (limit, limit))]


@pytest.mark.parametrize(
    ("inherited", "expected"),
    [
        (("inf", "inf"), ("max", "max")),
        ((1024**3, "inf"), (1024**3, "max")),
        ((1024**3, 2 * 1024**3), (1024**3, 2 * 1024**3)),
        ((4 * 1024**3, 8 * 1024**3), ("max", "max")),
    ],
)
def test_pdf_worker_memory_limit_only_lowers(monkeypatch, inherited, expected):
    resource = pytest.importorskip("resource")
    values = {
        "inf": resource.RLIM_INFINITY,
        "max": _pdf_render_worker._MAX_MEMORY_BYTES,
    }
    calls = []
    monkeypatch.setattr(
        resource, "getrlimit", lambda limit: tuple(values.get(v, v) for v in inherited)
    )
    monkeypatch.setattr(
        resource, "setrlimit", lambda limit, new: calls.append((limit, new))
    )

    _pdf_render_worker._limit_memory()

    assert calls == [(resource.RLIMIT_AS, tuple(values.get(v, v) for v in expected))]
