"""Tests for the user-facing errors of a rejected file-analysis request.

PC-5223: a Claude model rejecting a CSV with a 400 reached the user as
"Bad Request" / Unknown with "please try again later" -- nothing said which
file failed or that retrying cannot help. The file-analysis mapping names the
files and the fix, and like the generic mapping never quotes the provider's
message.
"""

import httpx
import pytest
from uipath.llm_client import UiPathAPIError, UiPathError, UiPathLLMErrorCode
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.exceptions.exceptions import (
    AgentRuntimeError,
    AgentRuntimeErrorCode,
)
from uipath_langchain.agent.exceptions.llm import (
    describe_attachment,
    raise_for_file_analysis_http_error,
    raise_for_llm_client_error,
    raise_for_provider_http_error,
)

_ANTHROPIC_MEDIA_TYPE_400: dict[str, object] = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": (
            "messages.0.content.1.document.source.base64.media_type: "
            "Input should be 'application/pdf'"
        ),
    },
}

_FILES = [describe_attachment("Budget.csv", "text/csv")]


def _api_error(status_code: int, body: dict[str, object]) -> UiPathAPIError:
    request = httpx.Request("POST", "https://llm-gateway/completions")
    response = httpx.Response(status_code, request=request, json=body)
    return UiPathAPIError.from_response(response)


def _raised(
    error: UiPathAPIError, *, all_pdf: bool = False, rendered_pdf: bool = False
) -> AgentRuntimeError:
    with pytest.raises(AgentRuntimeError) as exc_info:
        raise_for_file_analysis_http_error(
            error, _FILES, all_pdf=all_pdf, rendered_pdf=rendered_pdf
        )
    return exc_info.value


def test_describe_attachment() -> None:
    assert describe_attachment("a.csv", "text/csv") == "'a.csv' (text/csv)"
    assert describe_attachment("x", "") == "'x' (no file type)"


def test_rejected_file_is_a_user_file_error_naming_the_file() -> None:
    raised = _raised(_api_error(400, _ANTHROPIC_MEDIA_TYPE_400))

    info = raised.error_info
    assert info.code.endswith(AgentRuntimeErrorCode.FILE_ERROR.value)
    assert info.category == UiPathErrorCategory.USER
    assert info.status == 400
    assert info.title == "The model could not read the attached files"
    assert "'Budget.csv' (text/csv)" in info.detail
    assert "Convert the file to PDF or use a different model" in info.detail
    assert "try again later" not in info.detail
    # The provider's own message is never copied to the user.
    assert "media_type" not in info.detail
    assert isinstance(raised.__cause__, UiPathAPIError)


@pytest.mark.parametrize(
    "message",
    [
        "prompt is too long: 1046814 tokens > 1000000 maximum",
        "Input is too long for requested model.",
        "Your input exceeds the context window of this model.",
        "The input token count (1200000) exceeds the maximum number of tokens "
        "allowed (1048576).",
    ],
)
def test_context_window_400_says_the_file_is_too_large(message: str) -> None:
    raised = _raised(_api_error(400, {"error": {"message": message}}))

    info = raised.error_info
    assert info.title == "The attached files are too large for the model"
    assert "'Budget.csv' (text/csv)" in info.detail
    assert "context window" in info.detail
    assert message not in info.detail


def test_gateway_rejection_uses_the_generic_mapping() -> None:
    """A 400 with the gateway's own ProblemDetails is not about the files."""
    raised = _raised(_api_error(400, {"status": 400, "detail": "Model is disabled"}))

    info = raised.error_info
    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value)
    assert info.detail == "Model is disabled"


def test_other_statuses_use_the_generic_mapping() -> None:
    raised = _raised(_api_error(500, {"error": {"message": "boom"}}))

    info = raised.error_info
    assert info.code.endswith(AgentRuntimeErrorCode.HTTP_ERROR.value)
    assert info.category == UiPathErrorCategory.SYSTEM


def test_unsupported_mime_type_names_the_attachments() -> None:
    error = UiPathError(
        error_code=UiPathLLMErrorCode.UNSUPPORTED_MIME_TYPE,
        detail="Unsupported MIME type: application/vnd.ms-outlook",
    )

    with pytest.raises(AgentRuntimeError) as exc_info:
        raise_for_llm_client_error(
            error, [describe_attachment("mail.msg", "application/vnd.ms-outlook")]
        )

    detail = exc_info.value.error_info.detail
    assert "'mail.msg' (application/vnd.ms-outlook)" in detail
    assert detail.endswith(
        "Provider detail: Unsupported MIME type: application/vnd.ms-outlook"
    )


def test_unsupported_mime_type_without_attachments_keeps_the_old_wording() -> None:
    error = UiPathError(error_code=UiPathLLMErrorCode.UNSUPPORTED_MIME_TYPE)

    with pytest.raises(AgentRuntimeError) as exc_info:
        raise_for_llm_client_error(error)

    assert exc_info.value.error_info.detail.startswith(
        "The model does not support the file type of this attachment."
    )


def test_rejected_pdfs_are_not_told_to_convert_to_pdf() -> None:
    body: dict[str, object] = {
        "error": {"message": "A maximum of 100 PDF pages may be provided."}
    }
    raised = _raised(_api_error(400, body), all_pdf=True)

    info = raised.error_info
    assert info.title == "The model could not read the attached files"
    assert "Convert the file to PDF" not in info.detail
    assert "password-protected" in info.detail


_INVALID_IMAGE_400: dict[str, object] = {
    "error": {"type": "invalid_request_error", "message": "invalid image"}
}


def test_rejected_rendered_pdfs_are_told_to_render_natively() -> None:
    """A PDF that rendered fine is not damaged; the model may not take images."""
    raised = _raised(_api_error(400, _INVALID_IMAGE_400), rendered_pdf=True)

    info = raised.error_info
    assert info.code.endswith(AgentRuntimeErrorCode.FILE_ERROR.value)
    assert info.title == "The model could not read the attached files"
    assert "pdfRenderingMode to 'native'" in info.detail
    assert "accepts images" in info.detail
    assert "password-protected" not in info.detail
    assert "Convert the file to PDF" not in info.detail
    assert "invalid image" not in info.detail


def test_rendered_pdf_flag_wins_over_all_pdf() -> None:
    raised = _raised(
        _api_error(400, _INVALID_IMAGE_400), all_pdf=True, rendered_pdf=True
    )

    info = raised.error_info
    assert "pdfRenderingMode to 'native'" in info.detail
    assert "password-protected" not in info.detail


def test_context_window_400_for_rendered_pdfs_says_too_large() -> None:
    body: dict[str, object] = {
        "error": {"message": "prompt is too long: 1046814 tokens > 1000000 maximum"}
    }
    raised = _raised(_api_error(400, body), rendered_pdf=True)

    info = raised.error_info
    assert info.title == "The attached files are too large for the model"
    assert "pdfRenderingMode" not in info.detail


def test_unsupported_mime_type_for_rendered_pdfs_advises_native_rendering() -> None:
    error = UiPathError(
        error_code=UiPathLLMErrorCode.UNSUPPORTED_MIME_TYPE,
        detail="Unsupported MIME type: image/jpeg",
    )

    with pytest.raises(AgentRuntimeError) as exc_info:
        raise_for_llm_client_error(
            error,
            [describe_attachment("doc.pdf", "application/pdf")],
            rendered_pdf=True,
        )

    info = exc_info.value.error_info
    assert info.title == "Unsupported file attachment format."
    assert "page images rendered from 'doc.pdf' (application/pdf)" in info.detail
    assert "pdfRenderingMode to 'native'" in info.detail
    assert "convert it to a supported format" not in info.detail
    assert info.detail.endswith("Provider detail: Unsupported MIME type: image/jpeg")


def test_content_filter_rejection_is_not_a_file_error() -> None:
    """Azure OpenAI's content filter is about policy, not the file's format."""
    body: dict[str, object] = {
        "error": {
            "code": "content_filter",
            "message": "The response was filtered due to the prompt triggering "
            "Azure OpenAI's content management policy.",
        }
    }
    info = _raised(_api_error(400, body)).error_info

    assert info.code.endswith(AgentRuntimeErrorCode.LLM_PROVIDER_BAD_REQUEST.value)
    assert info.category == UiPathErrorCategory.USER
    assert info.title == "The model provider's content filter blocked the request"
    assert "Budget.csv" not in info.detail


def test_schema_error_naming_content_filter_is_still_a_file_error() -> None:
    body: dict[str, object] = {
        "error": {
            "code": "invalid_request_error",
            "message": "Invalid schema for function 'content_filter_check'.",
        }
    }
    info = _raised(_api_error(400, body)).error_info

    assert info.title == "The model could not read the attached files"
    assert "Budget.csv" in info.detail


@pytest.mark.parametrize("detail", ["", "   "])
def test_blank_gateway_detail_is_no_gateway_rejection(detail: str) -> None:
    raised = _raised(_api_error(400, {"status": 400, "detail": detail}))

    assert raised.error_info.title == "The model could not read the attached files"


def test_generic_mapping_ignores_a_blank_gateway_detail() -> None:
    with pytest.raises(AgentRuntimeError) as exc_info:
        raise_for_provider_http_error(_api_error(400, {"detail": "   "}))

    assert exc_info.value.error_info.detail.startswith(
        "The model provider rejected the request as invalid."
    )


@pytest.mark.parametrize(
    ("message", "title"),
    [
        (
            "Too many images in request. Max allowed: 100",
            "The files sent to the model contain too many images or pages",
        ),
        (
            "messages.0.content.1.image.source.base64: image exceeds 5 MB maximum",
            "An image sent to the model is too large",
        ),
        (
            "The maximum document size is 4.5 MB.",
            "A document sent to the model is too large",
        ),
    ],
)
def test_named_file_limit_keeps_its_specific_error(message: str, title: str) -> None:
    """A 400 that names the file limit it hit keeps the generic mapping's error."""
    raised = _raised(_api_error(400, {"error": {"message": message}}))

    info = raised.error_info
    assert info.code.endswith(AgentRuntimeErrorCode.FILE_ERROR.value)
    assert info.title == title


@pytest.mark.parametrize(
    ("error_body", "headers"),
    [
        pytest.param(None, {"X-UiPath-LlmGateway-ErrorCode": "3040"}, id="header"),
        pytest.param(
            {"type": None, "code": None, "param": None},
            {},
            id="raw-passthrough-no-code",
        ),
    ],
)
def test_centralized_guardrail_block_is_not_a_file_error(
    error_body: dict[str, object] | None, headers: dict[str, str]
) -> None:
    """The gateway's AI Trust Layer policy blocked the request, not the model."""
    message = (
        "Request rejected due to Centralized guardrails harmful_content: Content "
        "safety violations detected: Violence found with a severity level of 4 >= "
        "configured threshold of 2 (inspected together with the attached file "
        "Budget-csv)"
    )
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://llm-gateway/completions"),
        json={"error": {"message": message, **(error_body or {})}},
        headers=headers,
    )
    raised = _raised(UiPathAPIError.from_response(response))

    info = raised.error_info
    assert info.code.endswith(
        AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_VIOLATION.value
    )
    assert info.title == "Guardrail violation"
    assert "AI Trust Layer" in info.detail
    assert info.detail.endswith("Centralized guardrails harmful_content")
    assert isinstance(raised.__cause__, UiPathAPIError)
