"""Inline media of the model's new input, uploaded for a guardrail that reads files."""

import copy
import hashlib
import re
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pytest_httpx import HTTPXMock
from uipath.core.guardrails import GuardrailSelector
from uipath.platform import UiPath
from uipath.platform.attachments import Attachment
from uipath.platform.guardrails import (
    BuiltInValidatorGuardrail,
    DetectionScope,
    GuardrailScope,
    with_detection_scope,
)
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain.agent.attachments.inline_media import (
    reads_inline_media,
    upload_inline_media,
)
from uipath_langchain.agent.exceptions import AgentRuntimeError, AgentRuntimeErrorCode

from .fake_uploads import (
    FakeUploads,
    encoded,
    inline_image,
    mcp_image,
    patch_uploads,
    png,
)

_HELD_ID = "7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10"
_FOLDER = "22222222-2222-2222-2222-222222222222"
_ERROR = AgentRuntimeError.full_code(AgentRuntimeErrorCode.TERMINATION_GUARDRAIL_ERROR)

_PNG = png("a card")
_PDF = b"%PDF-1.7 a card"
_WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "
_PNG_64, _PDF_64, _WAV_64 = encoded(_PNG), encoded(_PDF), encoded(_WAV)
_PNG_URL = f"data:image/png;base64,{_PNG_64}"
_PDF_URL = f"data:application/pdf;base64,{_PDF_64}"


@pytest.fixture
def uploads(monkeypatch: pytest.MonkeyPatch) -> FakeUploads:
    monkeypatch.setenv("UIPATH_FOLDER_KEY", _FOLDER)
    return patch_uploads(monkeypatch)


def _upload(
    uploads: FakeUploads, *parts: Any, held_ids: tuple[str, ...] = (), **options: Any
) -> dict[str, Attachment]:
    return upload_inline_media(
        [HumanMessage(content=list(parts))],
        guardrail_name="PII",
        held_ids=held_ids,
        get_uipath=lambda: uploads.client,
        **options,
    )


def _refusal(uploads: FakeUploads, *parts: Any) -> Any:
    with pytest.raises(AgentRuntimeError) as raised:
        _upload(uploads, *parts)
    assert uploads.files == []
    return raised.value.error_info


_SHAPES: dict[str, tuple[dict[str, Any], bytes, str, str]] = {
    # shape -> (part, uploaded bytes, type, name)
    "standard": (
        {"type": "image", "base64": _PNG_64, "mime_type": "image/png"},
        _PNG,
        "image/png",
        r"inline-image-[0-9a-f]{8}\.png",
    ),
    "standard, a file with a name": (
        {
            "type": "file",
            "base64": _PDF_64,
            "mime_type": "application/pdf",
            "extras": {"filename": "in/cv.pdf"},
        },
        _PDF,
        "application/pdf",
        r"cv\.pdf",
    ),
    "standard, wrapped lines": (
        {
            "type": "image",
            "base64": f"{_PNG_64[:8]}\n{_PNG_64[8:]}\n",
            "mime_type": "image/png",
        },
        _PNG,
        "image/png",
        r"inline-image-[0-9a-f]{8}\.png",
    ),
    "standard, a data URL": (
        {"type": "image", "url": _PNG_URL},
        _PNG,
        "image/png",
        r"inline-image-[0-9a-f]{8}\.png",
    ),
    "standard, a video": (
        {"type": "video", "base64": encoded(b"frames"), "mime_type": "video/mp4"},
        b"frames",
        "video/mp4",
        r"inline-video-[0-9a-f]{8}\.mp4",
    ),
    "OpenAI image": (
        {"type": "image_url", "image_url": {"url": _PNG_URL, "detail": "low"}},
        _PNG,
        "image/png",
        r"inline-image-[0-9a-f]{8}\.png",
    ),
    "OpenAI image as a bare string": (
        {"type": "image_url", "image_url": _PNG_URL},
        _PNG,
        "image/png",
        r"inline-image-[0-9a-f]{8}\.png",
    ),
    "OpenAI image with cache_control": (
        {
            "type": "image_url",
            "image_url": {"url": _PNG_URL},
            "cache_control": {"type": "ephemeral"},
        },
        _PNG,
        "image/png",
        r"inline-image-[0-9a-f]{8}\.png",
    ),
    "OpenAI Responses image": (
        {"type": "input_image", "image_url": _PNG_URL, "file_id": None},
        _PNG,
        "image/png",
        r"inline-image-[0-9a-f]{8}\.png",
    ),
    "OpenAI file": (
        {"type": "file", "file": {"file_data": _PDF_URL, "filename": "cv.pdf"}},
        _PDF,
        "application/pdf",
        r"cv\.pdf",
    ),
    "OpenAI file with an empty file id": (
        {"type": "file", "file": {"file_data": _PDF_URL, "file_id": None}},
        _PDF,
        "application/pdf",
        r"inline-file-[0-9a-f]{8}\.pdf",
    ),
    "OpenAI file whose data URL has parameters": (
        {
            "type": "file",
            "file": {
                "file_data": f"data:application/pdf;name=cv.pdf;base64,{_PDF_64}",
                "filename": "cv.pdf",
            },
        },
        _PDF,
        "application/pdf",
        r"cv\.pdf",
    ),
    "OpenAI Responses file": (
        {"type": "input_file", "file_data": _PDF_URL, "filename": "cv.pdf"},
        _PDF,
        "application/pdf",
        r"cv\.pdf",
    ),
    "OpenAI audio": (
        {"type": "input_audio", "input_audio": {"data": _WAV_64, "format": "wav"}},
        _WAV,
        "audio/wav",
        r"inline-audio-[0-9a-f]{8}(\.wav)?",
    ),
    "Anthropic image": (
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": _PNG_64},
        },
        _PNG,
        "image/png",
        r"inline-image-[0-9a-f]{8}\.png",
    ),
    "Anthropic plain-text document": (
        {
            "type": "document",
            "source": {
                "type": "text",
                "media_type": "text/plain",
                "data": "Zoë, jane@example.com",
            },
        },
        "Zoë, jane@example.com".encode(),
        "text/plain",
        r"inline-file-[0-9a-f]{8}\.txt",
    ),
    "v0": (
        {
            "type": "file",
            "source_type": "base64",
            "data": _PDF_64,
            "mime_type": "application/pdf",
            "filename": "C:\\in\\cv.pdf",
        },
        _PDF,
        "application/pdf",
        r"cv\.pdf",
    ),
    "v0 plain text": (
        {"type": "file", "source_type": "text", "text": "jane@example.com"},
        b"jane@example.com",
        "text/plain",
        r"inline-file-[0-9a-f]{8}\.txt",
    ),
    "MCP": (
        {"type": "image", "data": _PNG_64, "mimeType": "image/png"},
        _PNG,
        "image/png",
        r"inline-image-[0-9a-f]{8}\.png",
    ),
    "Google": (
        {"type": "media", "data": _PDF_64, "mime_type": "application/pdf"},
        _PDF,
        "application/pdf",
        r"inline-file-[0-9a-f]{8}\.pdf",
    ),
    "Google, raw bytes": (
        {"type": "media", "data": _PDF, "mime_type": "application/pdf"},
        _PDF,
        "application/pdf",
        r"inline-file-[0-9a-f]{8}\.pdf",
    ),
}


class TestUpload:
    @pytest.mark.parametrize("shape", list(_SHAPES))
    def test_each_shape_is_uploaded_and_linked_to_the_job(
        self, uploads: FakeUploads, shape: str
    ) -> None:
        part, content, mime_type, name = _SHAPES[shape]
        original = copy.deepcopy(part)

        files = _upload(uploads, part)

        [(uploaded_name, uploaded)] = uploads.files
        [file] = files.values()
        assert uploaded == content
        assert re.fullmatch(name, uploaded_name)
        assert list(files) == uploads.ids == [str(file.id)]
        assert (file.full_name, file.mime_type) == (uploaded_name, mime_type)
        assert uploads.links == [(uploads.ids[0], uploads.job_key)]
        assert uploads.folders == [_FOLDER, _FOLDER]
        assert part == original

    def test_the_files_keep_the_order_of_the_new_messages(
        self, uploads: FakeUploads
    ) -> None:
        messages: list[BaseMessage] = [
            HumanMessage([inline_image("earlier turn")]),
            AIMessage("", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
            ToolMessage([mcp_image("first"), "text"], tool_call_id="c1"),
            HumanMessage([inline_image("second")]),
        ]

        files = upload_inline_media(
            messages,
            guardrail_name="PII",
            held_ids=(),
            get_uipath=lambda: uploads.client,
        )

        assert [content for _, content in uploads.files] == [
            png("first"),
            png("second"),
        ]
        assert list(files) == uploads.ids

    def test_no_client_is_built_without_inline_media(self) -> None:
        def no_client() -> UiPath:
            raise AssertionError("a client was built")

        assert (
            upload_inline_media(
                [HumanMessage("hello")],
                guardrail_name="PII",
                held_ids=(),
                get_uipath=no_client,
            )
            == {}
        )

    def test_a_part_tagged_with_a_held_file_is_that_file(
        self, uploads: FakeUploads
    ) -> None:
        tagged = {**inline_image(), "extras": {"uipath_attachment_id": _HELD_ID}}
        tagged["extras"]["uipath_attachment_id"] = _HELD_ID.upper()

        assert _upload(uploads, tagged, held_ids=(_HELD_ID,)) == {}
        assert uploads.files == []

    def test_a_part_tagged_with_a_file_the_run_does_not_hold_is_uploaded(
        self, uploads: FakeUploads
    ) -> None:
        extras = {"uipath_attachment_id": _HELD_ID, "uipath_file_name": "card.png"}

        _upload(uploads, {**inline_image(), "extras": extras})

        assert uploads.files == [("card.png", _PNG)]

    def test_bytes_the_guardrail_checked_are_skipped(
        self, uploads: FakeUploads
    ) -> None:
        """They are not uploaded, and don't count towards the five files."""
        pages = [inline_image(str(page)) for page in range(6)]
        checked = hashlib.sha256(png("0")).hexdigest()

        files = _upload(uploads, *pages, checked_digests={checked})

        assert [content for _, content in uploads.files] == [
            png(str(page)) for page in range(1, 6)
        ]
        assert list(files) == uploads.ids

    def test_identical_bytes_are_one_file(self, uploads: FakeUploads) -> None:
        files = _upload(uploads, inline_image(), mcp_image(), *[inline_image()] * 5)

        assert len(uploads.files) == len(files) == 1

    def test_bytes_uploaded_before_are_not_uploaded_again(
        self, uploads: FakeUploads
    ) -> None:
        first = _upload(uploads, inline_image())

        again = _upload(uploads, mcp_image(), inline_image("another"))

        assert len(uploads.files) == 2
        assert list(again) == [*first, uploads.ids[1]]

    def test_another_job_uploads_the_same_bytes_again(
        self, uploads: FakeUploads, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _upload(uploads, inline_image())
        monkeypatch.setenv("UIPATH_JOB_KEY", str(uuid4()))

        _upload(uploads, inline_image())

        assert len(uploads.files) == 2

    def test_without_a_job_the_file_is_uploaded_and_not_linked(
        self, uploads: FakeUploads, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("UIPATH_JOB_KEY")

        files = _upload(uploads, inline_image(str(uuid4())))

        assert list(files) == uploads.ids
        assert uploads.links == []


class TestTypeAndName:
    @pytest.mark.parametrize(
        ("declared", "content", "expected"),
        [
            ("image/jpeg", _PNG, "image/png"),
            (None, _PNG, "image/png"),
            ("application/pdf; name=cv.pdf", _PDF, "application/pdf"),
            (None, b"unknown", "application/octet-stream"),
            ("not a type", b"unknown", "application/octet-stream"),
            (f"application/{'x' * 255}", b"unknown", "application/octet-stream"),
        ],
        ids=[
            "signature",
            "undeclared-image",
            "parameters",
            "undeclared",
            "malformed",
            "long",
        ],
    )
    def test_the_type_is_one_the_service_accepts(
        self, uploads: FakeUploads, declared: Any, content: bytes, expected: str
    ) -> None:
        part = {"type": "file", "base64": encoded(content), "mime_type": declared}

        [file] = _upload(uploads, part).values()

        assert file.mime_type == expected

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("n" * 126 + ".png", "n" * 126 + r"\.png"),
            ("n" * 127 + ".png", r"inline-image-[0-9a-f]{8}\.png"),
            ("folder/", "folder"),
            ("..", r"inline-image-[0-9a-f]{8}\.png"),
            ("", r"inline-image-[0-9a-f]{8}\.png"),
            (7, r"inline-image-[0-9a-f]{8}\.png"),
        ],
        ids=["longest", "too-long", "folder", "parent", "empty", "not-text"],
    )
    def test_a_name_the_service_would_reject_is_replaced(
        self, uploads: FakeUploads, name: Any, expected: str
    ) -> None:
        _upload(uploads, {**inline_image(), "extras": {"filename": name}})

        [(uploaded_name, _)] = uploads.files
        assert re.fullmatch(expected, uploaded_name)


_URL = "https://example.com/card.png?sig=secret"
_REFUSED: dict[str, tuple[dict[str, Any], str]] = {
    # shape -> (part, reason)
    "a URL": ({"type": "image", "url": _URL}, "URL"),
    "an OpenAI URL": ({"type": "image_url", "image_url": {"url": _URL}}, "URL"),
    "an OpenAI URL with cache_control": (
        {"type": "image_url", "image_url": {"url": _URL}, "cache_control": {}},
        "URL",
    ),
    "an Anthropic URL": (
        {"type": "image", "source": {"type": "url", "url": _URL}},
        "URL",
    ),
    "a gs:// URI": (
        {"type": "media", "file_uri": "gs://bucket/card.png", "mime_type": "image/png"},
        "URL",
    ),
    "a standard file id": ({"type": "file", "file_id": "file-1"}, "file id"),
    "an OpenAI file id": ({"type": "file", "file": {"file_id": "file-1"}}, "file id"),
    "an OpenAI Responses file URL": ({"type": "input_file", "file_url": _URL}, "URL"),
    "an OpenAI Responses file id": (
        {"type": "input_file", "file_id": "file-1"},
        "file id",
    ),
    "a v0 file id": ({"type": "file", "source_type": "id", "id": "f1"}, "file id"),
    "invalid base64": ({"type": "image", "base64": "not base64!"}, "can't be read"),
    "invalid base64 in a data URL": (
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,@@"}},
        "can't be read",
    ),
    "a data URL that is not base64": (
        {"type": "image", "url": "data:text/plain,hello"},
        "can't be read",
    ),
    "raw bytes where base64 is expected": (
        {"type": "image", "base64": _PNG},
        "can't be read",
    ),
    "empty base64": ({"type": "image", "base64": ""}, "can't be read"),
    "empty MCP data": (
        {"type": "image", "data": "", "mimeType": "image/png"},
        "can't be read",
    ),
    "no source": ({"type": "image", "mime_type": "image/png"}, "can't be read"),
    "an unknown source": (
        {"type": "document", "source": {"type": "content", "content": []}},
        "can't be read",
    ),
    "base64 and a URL": (
        {"type": "image", "base64": _PNG_64, "url": _URL},
        "more than one source",
    ),
    "standard and MCP bytes": (
        {"type": "image", "base64": _PNG_64, "data": encoded(png("other"))},
        "more than one source",
    ),
    "v0 bytes and a URL": (
        {"type": "image", "source_type": "base64", "data": _PNG_64, "url": _URL},
        "more than one source",
    ),
    "Anthropic and standard bytes": (
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": _PNG_64},
            "base64": encoded(png("other")),
        },
        "more than one source",
    ),
    "OpenAI file data and a file id": (
        {"type": "file", "file": {"file_data": _PDF_URL, "file_id": "file-1"}},
        "more than one source",
    ),
}


class TestMediaThatCannotBeSent:
    @pytest.mark.parametrize("shape", list(_REFUSED))
    def test_it_ends_the_run_and_nothing_is_uploaded(
        self, uploads: FakeUploads, shape: str
    ) -> None:
        part, reason = _REFUSED[shape]

        error = _refusal(uploads, inline_image(), part)

        assert error.code == _ERROR
        assert error.category == UiPathErrorCategory.USER
        assert "'PII'" in error.detail
        assert reason in error.detail
        assert "job attachment" in error.detail
        assert "example.com" not in error.detail

    def test_the_detail_names_the_kind_of_media(self, uploads: FakeUploads) -> None:
        error = _refusal(uploads, {"type": "image_url", "image_url": {"url": _URL}})

        assert "the image" in error.detail

    def test_more_files_than_one_check_takes_end_the_run(
        self, uploads: FakeUploads
    ) -> None:
        error = _refusal(uploads, *(inline_image(str(page)) for page in range(6)))

        assert error.code == _ERROR
        assert error.category == UiPathErrorCategory.USER
        assert "'PII'" in error.detail
        assert "6" in error.detail and "5" in error.detail

    def test_five_files_are_sent(self, uploads: FakeUploads) -> None:
        files = _upload(uploads, *(inline_image(str(page)) for page in range(5)))

        assert len(files) == 5


class TestFailedUpload:
    """Through the SDK's own services, whose errors can quote a storage URL."""

    _BASE = "https://example.com/org/tenant"
    _BLOB = "https://storage.example.com/blob?sig=secret"
    _ID = "44444444-4444-4444-4444-444444444444"

    @pytest.fixture(autouse=True)
    def _signed_in(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("UIPATH_URL", self._BASE)
        monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "token")
        monkeypatch.setenv("UIPATH_FOLDER_KEY", _FOLDER)
        monkeypatch.setenv("UIPATH_JOB_KEY", str(uuid4()))

    def _create_attachment(self, httpx_mock: HTTPXMock) -> None:
        access = {"Uri": self._BLOB, "Headers": {}, "RequiresAuth": False}
        httpx_mock.add_response(
            url=f"{self._BASE}/orchestrator_/odata/Attachments",
            method="POST",
            json={"Id": self._ID, "BlobFileAccess": access},
            is_reusable=True,
        )

    @staticmethod
    def _failure() -> AgentRuntimeError:
        with pytest.raises(AgentRuntimeError) as raised:
            upload_inline_media(
                [HumanMessage([inline_image()])],
                guardrail_name="PII",
                held_ids=(),
                get_uipath=UiPath,
            )
        return raised.value

    def _assert_system_error(
        self, error: AgentRuntimeError, cause: str, status: int | None
    ) -> None:
        info = error.error_info
        assert info.code == _ERROR
        assert info.category == UiPathErrorCategory.SYSTEM
        assert info.status == status
        assert "'PII'" in info.detail
        assert cause in info.detail
        assert "secret" not in info.detail
        assert "storage.example.com" not in info.detail
        assert error.__cause__ is None and error.__suppress_context__

    def test_storage_refuses_the_upload(self, httpx_mock: HTTPXMock) -> None:
        self._create_attachment(httpx_mock)
        httpx_mock.add_response(url=self._BLOB, method="PUT", status_code=403)

        self._assert_system_error(self._failure(), "HTTPStatusError, HTTP 403", 403)

    def test_a_file_that_cannot_be_linked_is_uploaded_again_next_time(
        self, httpx_mock: HTTPXMock
    ) -> None:
        self._create_attachment(httpx_mock)
        httpx_mock.add_response(url=self._BLOB, method="PUT", is_reusable=True)
        httpx_mock.add_response(
            url=f"{self._BASE}/orchestrator_/api/JobAttachments/Post",
            method="POST",
            status_code=403,
            text=self._BLOB,
            is_reusable=True,
        )

        self._assert_system_error(self._failure(), "EnrichedException, HTTP 403", 403)
        self._failure()

        assert len(httpx_mock.get_requests(method="PUT")) == 2

    def test_a_run_that_is_not_signed_in(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("UIPATH_URL")
        monkeypatch.delenv("UIPATH_ACCESS_TOKEN")

        self._assert_system_error(self._failure(), "Error", None)


def _guardrail(
    scope: DetectionScope | None, byo_validator_name: str | None = None
) -> BuiltInValidatorGuardrail:
    guardrail = BuiltInValidatorGuardrail(
        id="g",
        name="PII",
        enabled_for_evals=True,
        selector=GuardrailSelector(scopes=[GuardrailScope.LLM]),
        guardrail_type="builtInValidator",
        validator_type="pii_detection",
        validator_parameters=[],
        byo_validator_name=byo_validator_name,
    )
    return with_detection_scope(guardrail, scope)


@pytest.mark.parametrize(
    ("guardrail", "expected"),
    [
        (_guardrail(DetectionScope.FILES), True),
        (_guardrail(DetectionScope.BOTH), True),
        (_guardrail(DetectionScope.TEXT), False),
        (_guardrail(None), False),
        (_guardrail(DetectionScope.BOTH, "my-validator"), False),
    ],
    ids=["files", "both", "text", "no-scope", "byo"],
)
def test_only_a_guardrail_that_reads_files_reads_inline_media(
    guardrail: BuiltInValidatorGuardrail, expected: bool
) -> None:
    assert reads_inline_media(guardrail) is expected
