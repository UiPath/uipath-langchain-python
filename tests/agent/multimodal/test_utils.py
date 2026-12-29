"""Tests for multimodal — file download, size limits, and content block creation."""

import base64
import io
import json
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from langchain_core.messages import HumanMessage, convert_to_openai_data_block
from PIL import Image
from pytest_httpx import HTTPXMock
from uipath.runtime.errors import UiPathErrorCategory

from tests.agent.multimodal._downloads import (
    STREAM_DOWNLOAD,
    streamed_download_base64,
)
from uipath_langchain.agent.exceptions import AgentRuntimeError
from uipath_langchain.agent.multimodal.invoke import (
    build_file_content_blocks_for,
    file_part_filename,
)
from uipath_langchain.agent.multimodal.types import (
    IMAGE_FORMATS,
    MAX_FILE_SIZE_BYTES,
    FileInfo,
)
from uipath_langchain.agent.multimodal.utils import (
    FileTooLargeError,
    accepts_only_pdf_documents,
    base64_head,
    content_mime_type,
    decode_text,
    download_file_base64,
    download_with_head,
    encode_streamed_base64,
    is_bmp,
    is_image,
    is_text,
    is_tiff,
    is_unlabeled_text,
    may_be_image,
    normalize_mime_type,
)

FILE_URL = "https://blob.storage.example.com/file.pdf"
UTILS_LOGGER = "uipath_langchain.agent.multimodal.utils"


def _make_tiff(num_pages: int = 1, width: int = 2, height: int = 2) -> bytes:
    """Create a minimal valid TIFF image with the given number of pages."""
    frames = [
        Image.new("RGBA", (width, height), color=(i * 40, 0, 0, 255))
        for i in range(num_pages)
    ]
    buf = io.BytesIO()
    frames[0].save(buf, format="TIFF", save_all=True, append_images=frames[1:])
    return buf.getvalue()


def _make_bmp(width: int = 2, height: int = 2) -> bytes:
    """Create a minimal valid BMP image."""
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(buf, format="BMP")
    return buf.getvalue()


def _retry_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == UTILS_LOGGER and record.levelno == logging.WARNING
    ]


@pytest.fixture
def retry_sleep(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    sleep = AsyncMock()
    monkeypatch.setattr(
        "uipath_langchain.agent.multimodal.utils.asyncio",
        SimpleNamespace(sleep=sleep),
    )
    return sleep


class _ChunkedStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


async def _async_iter(chunks: list[bytes]):
    """Helper: wrap a list of byte chunks as an async iterator."""
    for chunk in chunks:
        yield chunk


class TestEncodeStreamedBase64:
    """Tests for encode_streamed_base64 — incremental encoding with size limit."""

    async def test_encodes_single_chunk(self) -> None:
        content = b"hello world"
        result = await encode_streamed_base64(_async_iter([content]))
        assert result == base64.b64encode(content).decode("ascii")

    async def test_encodes_multiple_chunks(self) -> None:
        chunks = [b"hello ", b"world"]
        result = await encode_streamed_base64(_async_iter(chunks))
        assert result == base64.b64encode(b"hello world").decode("ascii")

    async def test_encodes_empty_stream(self) -> None:
        result = await encode_streamed_base64(_async_iter([]))
        assert result == ""

    async def test_encodes_single_byte_chunks(self) -> None:
        """Handles worst-case chunking where every chunk is 1 byte."""
        data = b"abcdefgh"
        chunks = [bytes([b]) for b in data]
        result = await encode_streamed_base64(_async_iter(chunks))
        assert result == base64.b64encode(data).decode("ascii")

    async def test_rejects_when_exceeds_max_size(self) -> None:
        chunks = [b"x" * 60, b"x" * 60]
        with pytest.raises(ValueError, match="exceeds"):
            await encode_streamed_base64(_async_iter(chunks), max_size=100)

    async def test_allows_exactly_at_limit(self) -> None:
        content = b"x" * 100
        result = await encode_streamed_base64(_async_iter([content]), max_size=100)
        assert result == base64.b64encode(content).decode("ascii")

    async def test_unlimited_when_max_size_zero(self) -> None:
        content = b"x" * 10_000
        result = await encode_streamed_base64(_async_iter([content]), max_size=0)
        assert result == base64.b64encode(content).decode("ascii")

    async def test_error_message_formats_as_mb(self) -> None:
        """Error message shows MB, not raw bytes."""
        limit = 10 * 1024 * 1024  # 10 MB
        chunks = [b"x" * (limit + 1)]
        with pytest.raises(ValueError, match=r"10 MB.*limit"):
            await encode_streamed_base64(_async_iter(chunks), max_size=limit)


XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class TestNormalizeMimeType:
    """Tests for normalize_mime_type — the filename extension repairs a wrong label."""

    def test_csv_declared_as_excel_becomes_text_csv(self) -> None:
        """The prod failure: Windows labels .csv as application/vnd.ms-excel and
        OpenAI then parses the text as a corrupt binary workbook."""
        result = normalize_mime_type(
            "application/vnd.ms-excel", "Factset_Output_20260923.csv"
        )
        assert result == "text/csv"

    def test_matching_type_is_unchanged(self) -> None:
        assert normalize_mime_type("text/csv", "data.csv") == "text/csv"
        assert normalize_mime_type("application/pdf", "doc.pdf") == "application/pdf"
        assert normalize_mime_type(XLSX_MIME, "EOD Pricing_EM.xlsx") == XLSX_MIME

    def test_real_xls_keeps_excel_type(self) -> None:
        result = normalize_mime_type("application/vnd.ms-excel", "legacy.xls")
        assert result == "application/vnd.ms-excel"

    def test_accepted_alias_is_unchanged(self) -> None:
        assert normalize_mime_type("application/csv", "data.csv") == "application/csv"
        assert normalize_mime_type("image/jpg", "photo.jpg") == "image/jpg"
        assert normalize_mime_type("text/xml", "feed.xml") == "text/xml"

    def test_parameters_do_not_trigger_a_rewrite(self) -> None:
        declared = "text/csv; charset=utf-8"
        assert normalize_mime_type(declared, "data.csv") == declared

    def test_comparison_is_case_insensitive(self) -> None:
        assert normalize_mime_type("Text/CSV", "DATA.CSV") == "Text/CSV"
        assert (
            normalize_mime_type("Application/Vnd.MS-Excel", "Report.CSV") == "text/csv"
        )

    def test_xlsx_declared_as_legacy_excel_becomes_xlsx(self) -> None:
        result = normalize_mime_type("application/vnd.ms-excel", "book.xlsx")
        assert result == XLSX_MIME

    def test_tsv_declared_as_excel_becomes_tab_separated_text(self) -> None:
        result = normalize_mime_type("application/vnd.ms-excel", "data.tsv")
        assert result == "text/tab-separated-values"

    def test_xlsx_declared_as_plain_text_becomes_xlsx(self) -> None:
        assert normalize_mime_type("text/plain", "book.xlsx") == XLSX_MIME

    @pytest.mark.parametrize(
        ("declared", "name"),
        [
            ("image/png", "photo.bmp"),
            ("image/png", "photo.tif"),
            ("image/tiff", "photo.png"),
            ("application/pdf", "export.bmp"),
            ("application/pdf", "export.tif"),
            ("text/plain", "data.csv"),
            ("application/json", "data.csv"),
        ],
    )
    def test_declared_type_wins_over_the_extension(
        self, declared: str, name: str
    ) -> None:
        assert normalize_mime_type(declared, name) == declared

    def test_generic_octet_stream_is_replaced_for_known_extension(self) -> None:
        result = normalize_mime_type("application/octet-stream", "scan.png")
        assert result == "image/png"

    def test_missing_type_is_derived_from_known_extension(self) -> None:
        assert normalize_mime_type("", "report.pdf") == "application/pdf"
        assert normalize_mime_type("", "notes.txt") == "text/plain"

    def test_unknown_extension_keeps_declared_type(self) -> None:
        declared = "application/octet-stream"
        assert normalize_mime_type(declared, "blob.bin") == declared
        assert normalize_mime_type("", "blob.bin") == ""

    def test_no_extension_keeps_declared_type(self) -> None:
        assert normalize_mime_type("text/plain", "README") == "text/plain"
        assert normalize_mime_type("text/plain", "trailing.") == "text/plain"
        assert normalize_mime_type("text/plain", "") == "text/plain"

    def test_only_the_last_suffix_counts(self) -> None:
        assert (
            normalize_mime_type("application/gzip", "dump.csv.gz") == "application/gzip"
        )
        assert (
            normalize_mime_type("application/x-tar", "data.tar.csv")
            == "application/x-tar"
        )

    def test_masked_filename_keeps_its_extension(self) -> None:
        """PII-masked copies are renamed with a prefix and must normalize the same."""
        result = normalize_mime_type(
            "application/vnd.ms-excel", "pii_masked_Factset_Output_20260923.csv"
        )
        assert result == "text/csv"


class TestDownloadWithHead:
    @pytest.mark.parametrize("data", [b"", b"abc", b"x" * 18, b"y" * 100])
    async def test_yields_the_head_and_the_whole_file_from_one_request(
        self, data: bytes, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, content=data)

        async with download_with_head(FILE_URL) as (head, chunks):
            body = b"".join([chunk async for chunk in chunks])

        assert head == data[:18]
        assert body == data
        assert len(httpx_mock.get_requests()) == 1

    async def test_enforces_the_size_limit_while_peeking(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, content=b"x" * 50)

        with pytest.raises(FileTooLargeError):
            async with download_with_head(FILE_URL, max_size=10) as (_, chunks):
                [chunk async for chunk in chunks]


class TestDownloadFileBase64:
    """Tests for download_file_base64 — streaming download with optional size limit."""

    async def test_downloads_and_encodes(self, httpx_mock: HTTPXMock) -> None:
        content = b"hello world"
        httpx_mock.add_response(url=FILE_URL, content=content)

        result = await download_file_base64(FILE_URL)

        assert result == base64.b64encode(content).decode("utf-8")

    async def test_http_error_propagates(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(url=FILE_URL, status_code=404)

        with pytest.raises(httpx.HTTPStatusError):
            await download_file_base64(FILE_URL)

    @pytest.mark.parametrize("status_code", [408, 429, 500, 502, 503, 504])
    async def test_retries_once_after_temporary_status(
        self,
        httpx_mock: HTTPXMock,
        retry_sleep: AsyncMock,
        caplog: pytest.LogCaptureFixture,
        status_code: int,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=UTILS_LOGGER)
        httpx_mock.add_response(url=FILE_URL, status_code=status_code)
        httpx_mock.add_response(url=FILE_URL, content=b"hello")

        result = await download_file_base64(FILE_URL)

        assert result == base64.b64encode(b"hello").decode("utf-8")
        retry_sleep.assert_awaited_once_with(1)
        assert len(httpx_mock.get_requests()) == 2
        assert _retry_warnings(caplog) == [
            f"Attachment download failed with HTTP {status_code}; retrying once in 1 s"
        ]

    async def test_retries_once_after_connection_error(
        self,
        httpx_mock: HTTPXMock,
        retry_sleep: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=UTILS_LOGGER)
        httpx_mock.add_exception(httpx.ConnectError("boom"))
        httpx_mock.add_response(url=FILE_URL, content=b"hello")

        result = await download_file_base64(FILE_URL)

        assert result == base64.b64encode(b"hello").decode("utf-8")
        retry_sleep.assert_awaited_once_with(1)
        assert len(httpx_mock.get_requests()) == 2
        assert _retry_warnings(caplog) == [
            "Attachment download failed with ConnectError; retrying once in 1 s"
        ]

    async def test_retry_log_omits_url_and_headers(
        self,
        httpx_mock: HTTPXMock,
        retry_sleep: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.DEBUG, logger=UTILS_LOGGER)
        url = FILE_URL + "?sig=SECRET-SAS"
        httpx_mock.add_response(url=url, status_code=503)
        httpx_mock.add_response(url=url, content=b"hello")

        await download_file_base64(
            url, headers={"Authorization": "Bearer SECRET-TOKEN"}
        )

        assert len(_retry_warnings(caplog)) == 1
        assert "SECRET" not in caplog.text
        assert "blob.storage" not in caplog.text

    async def test_does_not_log_when_first_attempt_succeeds(
        self,
        httpx_mock: HTTPXMock,
        retry_sleep: AsyncMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=UTILS_LOGGER)
        httpx_mock.add_response(url=FILE_URL, content=b"hello")

        await download_file_base64(FILE_URL)

        retry_sleep.assert_not_awaited()
        assert _retry_warnings(caplog) == []

    async def test_fails_with_same_error_after_second_temporary_status(
        self, httpx_mock: HTTPXMock, retry_sleep: AsyncMock
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, status_code=503)
        httpx_mock.add_response(url=FILE_URL, status_code=503)

        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await download_file_base64(FILE_URL)

        assert exc_info.value.response.status_code == 503
        retry_sleep.assert_awaited_once_with(1)
        assert len(httpx_mock.get_requests()) == 2

    async def test_fails_with_same_error_after_second_connection_error(
        self, httpx_mock: HTTPXMock, retry_sleep: AsyncMock
    ) -> None:
        httpx_mock.add_exception(httpx.ConnectError("boom"))
        httpx_mock.add_exception(httpx.ConnectError("boom"))

        with pytest.raises(httpx.ConnectError):
            await download_file_base64(FILE_URL)

        retry_sleep.assert_awaited_once_with(1)
        assert len(httpx_mock.get_requests()) == 2

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    async def test_does_not_retry_permanent_status(
        self,
        httpx_mock: HTTPXMock,
        retry_sleep: AsyncMock,
        caplog: pytest.LogCaptureFixture,
        status_code: int,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=UTILS_LOGGER)
        httpx_mock.add_response(url=FILE_URL, status_code=status_code)

        with pytest.raises(httpx.HTTPStatusError):
            await download_file_base64(FILE_URL)

        retry_sleep.assert_not_awaited()
        assert len(httpx_mock.get_requests()) == 1
        assert _retry_warnings(caplog) == []

    @pytest.mark.parametrize(
        "error",
        [
            httpx.UnsupportedProtocol("bad scheme"),
            httpx.LocalProtocolError("bad request"),
            httpx.ProxyError("proxy refused"),
        ],
    )
    async def test_does_not_retry_non_temporary_transport_error(
        self,
        httpx_mock: HTTPXMock,
        retry_sleep: AsyncMock,
        caplog: pytest.LogCaptureFixture,
        error: Exception,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=UTILS_LOGGER)
        httpx_mock.add_exception(error)

        with pytest.raises(type(error)):
            await download_file_base64(FILE_URL)

        retry_sleep.assert_not_awaited()
        assert len(httpx_mock.get_requests()) == 1
        assert _retry_warnings(caplog) == []

    async def test_does_not_retry_error_while_reading_the_body(
        self, httpx_mock: HTTPXMock, retry_sleep: AsyncMock
    ) -> None:
        class _FailingStream(httpx.AsyncByteStream):
            async def __aiter__(self) -> Any:
                yield b"partial"
                raise httpx.ReadError("connection reset")

        httpx_mock.add_response(url=FILE_URL, stream=_FailingStream())

        with pytest.raises(httpx.ReadError):
            await download_file_base64(FILE_URL)

        retry_sleep.assert_not_awaited()
        assert len(httpx_mock.get_requests()) == 1

    async def test_does_not_retry_file_too_large(
        self, httpx_mock: HTTPXMock, retry_sleep: AsyncMock
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, content=b"x" * 100)

        with pytest.raises(FileTooLargeError):
            await download_file_base64(FILE_URL, max_size=10)

        retry_sleep.assert_not_awaited()
        assert len(httpx_mock.get_requests()) == 1

    async def test_rejects_via_content_length(self, httpx_mock: HTTPXMock) -> None:
        """Content-Length header triggers fast rejection before download."""
        oversized = b"x" * 200
        httpx_mock.add_response(url=FILE_URL, content=oversized)

        with pytest.raises(ValueError, match="exceeds"):
            await download_file_base64(FILE_URL, max_size=100)

    async def test_rejects_during_streaming(self, httpx_mock: HTTPXMock) -> None:
        """Streaming guard catches oversized files without Content-Length."""
        stream = _ChunkedStream([b"x" * 60, b"x" * 60])
        httpx_mock.add_response(
            url=FILE_URL,
            stream=stream,
            headers={"transfer-encoding": "chunked"},
        )

        with pytest.raises(ValueError, match="exceeds"):
            await download_file_base64(FILE_URL, max_size=100)

    async def test_invalid_content_length_falls_back_to_streaming(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """Malformed Content-Length should not crash download logic."""
        content = b"x" * 80
        httpx_mock.add_response(
            url=FILE_URL,
            content=content,
            headers={"content-length": "invalid"},
        )

        result = await download_file_base64(FILE_URL, max_size=100)

        assert result == base64.b64encode(content).decode("utf-8")

    async def test_unlimited_when_max_size_zero(self, httpx_mock: HTTPXMock) -> None:
        """Default max_size=0 allows any file size."""
        content = b"x" * 10_000
        httpx_mock.add_response(url=FILE_URL, content=content)

        result = await download_file_base64(FILE_URL, max_size=0)

        assert result == base64.b64encode(content).decode("utf-8")

    async def test_file_exactly_at_limit_succeeds(self, httpx_mock: HTTPXMock) -> None:
        content = b"x" * 100
        httpx_mock.add_response(url=FILE_URL, content=content)

        result = await download_file_base64(FILE_URL, max_size=100)

        assert result == base64.b64encode(content).decode("utf-8")


class TestBuildFileContentBlocksFor:
    """Tests for build_file_content_blocks_for — size limit enforced during download."""

    async def test_small_image_succeeds(self, httpx_mock: HTTPXMock) -> None:
        content = b"tiny image bytes"
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(url=FILE_URL, name="photo.png", mime_type="image/png")

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "image"

    @pytest.mark.parametrize(
        ("name", "mime_type", "content"),
        [
            ("doc.pdf", "application/pdf", b"%PDF-"),
            ("scan.tiff", "image/tiff", _make_tiff()),
        ],
    )
    async def test_sends_the_attachment_headers(
        self, httpx_mock: HTTPXMock, name: str, mime_type: str, content: bytes
    ) -> None:
        headers = {"Authorization": "Bearer token", "x-ms-version": "2021-08-06"}
        httpx_mock.add_response(url=FILE_URL, match_headers=headers, content=content)
        file_info = FileInfo(
            url=FILE_URL, name=name, mime_type=mime_type, headers=headers
        )

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert "Bearer token" not in repr(file_info)

    async def test_small_pdf_succeeds(self, httpx_mock: HTTPXMock) -> None:
        content = b"tiny pdf bytes"
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(url=FILE_URL, name="doc.pdf", mime_type="application/pdf")

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "file"

    async def test_rejects_file_exceeding_default_limit(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """Files larger than MAX_FILE_SIZE_BYTES are rejected."""
        oversized_content = b"x" * (MAX_FILE_SIZE_BYTES + 1)
        httpx_mock.add_response(url=FILE_URL, content=oversized_content)
        file_info = FileInfo(url=FILE_URL, name="huge.pdf", mime_type="application/pdf")

        with pytest.raises(AgentRuntimeError, match="exceeds") as exc_info:
            await build_file_content_blocks_for(file_info)

        info = exc_info.value.error_info
        assert info.title == "File attachment too large"
        assert info.category == UiPathErrorCategory.USER

    async def test_rejects_file_exceeding_custom_limit(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """The max_size parameter is respected."""
        content = b"x" * 100
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(url=FILE_URL, name="big.png", mime_type="image/png")

        with pytest.raises(AgentRuntimeError, match="exceeds"):
            await build_file_content_blocks_for(file_info, max_size=10)

    async def test_file_within_custom_limit_succeeds(
        self, httpx_mock: HTTPXMock
    ) -> None:
        content = b"abc"
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(url=FILE_URL, name="small.png", mime_type="image/png")

        blocks = await build_file_content_blocks_for(file_info, max_size=1000)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "image"

    async def test_arbitrary_mime_type_returns_file_block(
        self, httpx_mock: HTTPXMock
    ) -> None:
        content = b"col1,col2\n1,2\n"
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(url=FILE_URL, name="data.csv", mime_type="text/csv")

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "text/csv"

    async def test_unsupported_mime_type_returns_file_block(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """Format support is delegated to the LLM/provider (#842): an arbitrary
        MIME type is wrapped in a file block here, not rejected. A provider that
        cannot read it raises at the model-invocation boundary, where it is
        translated into a USER error."""
        content = b"\x00\x01\x02"
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(
            url=FILE_URL, name="blob.bin", mime_type="application/octet-stream"
        )

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "application/octet-stream"

    async def test_empty_mime_type_defaults_to_octet_stream(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """A binary attachment with no MIME type defaults to octet-stream and is
        passed through as a file block (delegated to the LLM)."""
        content = b"\x00\x01\x02"
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(url=FILE_URL, name="blob.bin", mime_type="")

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "application/octet-stream"

    async def test_error_includes_filename(self, httpx_mock: HTTPXMock) -> None:
        """A download error names the file."""
        content = b"x" * 200
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(
            url=FILE_URL, name="report.pdf", mime_type="application/pdf"
        )

        with pytest.raises(AgentRuntimeError, match="report.pdf"):
            await build_file_content_blocks_for(file_info, max_size=100)

    @pytest.mark.parametrize(
        "name, mime_type",
        [
            ("empty.pdf", "application/pdf"),
            ("empty.tif", "image/tiff"),
            ("empty.tiff", "image/tiff"),
            ("empty.tif", "image/x-tiff"),
            ("empty.tiff", ""),
        ],
    )
    async def test_empty_file_is_a_user_file_error(
        self, httpx_mock: HTTPXMock, name: str, mime_type: str
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, content=b"")
        file_info = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await build_file_content_blocks_for(file_info)

        info = exc_info.value.error_info
        assert info.title == "Attachment is empty"
        assert info.category == UiPathErrorCategory.USER
        assert f"'{name}'" in info.detail

    @pytest.mark.parametrize(
        "status_code, category",
        [
            (403, UiPathErrorCategory.SYSTEM),
            (404, UiPathErrorCategory.USER),
            (410, UiPathErrorCategory.USER),
            (500, UiPathErrorCategory.SYSTEM),
            (503, UiPathErrorCategory.SYSTEM),
        ],
    )
    @pytest.mark.parametrize(
        "name, mime_type", [("doc.pdf", "application/pdf"), ("scan.tiff", "image/tiff")]
    )
    async def test_failed_download_is_a_file_error_with_the_status(
        self,
        httpx_mock: HTTPXMock,
        retry_sleep: AsyncMock,
        status_code: int,
        category: UiPathErrorCategory,
        name: str,
        mime_type: str,
    ) -> None:
        httpx_mock.add_response(
            url=FILE_URL,
            status_code=status_code,
            text="The specified blob does not exist.",
            is_reusable=True,
        )
        file_info = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await build_file_content_blocks_for(file_info)

        info = exc_info.value.error_info
        assert info.title == "Attachment could not be downloaded"
        assert info.category == category
        assert info.status == status_code
        assert f"'{name}'" in info.detail
        assert f"HTTP {status_code}" in info.detail
        assert FILE_URL not in info.detail
        assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)

    async def test_download_error_without_a_reason_phrase_has_no_empty_parentheses(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, status_code=499)
        file_info = FileInfo(url=FILE_URL, name="doc.pdf", mime_type="application/pdf")

        with pytest.raises(AgentRuntimeError) as exc_info:
            await build_file_content_blocks_for(file_info)

        assert "()" not in exc_info.value.error_info.detail
        assert "HTTP 499." in exc_info.value.error_info.detail

    @pytest.mark.parametrize(
        "error",
        [
            httpx.ReadTimeout("timed out"),
            httpx.ConnectError("refused"),
            httpx.RemoteProtocolError("peer closed connection"),
        ],
    )
    @pytest.mark.parametrize(
        "name, mime_type", [("doc.pdf", "application/pdf"), ("scan.tiff", "image/tiff")]
    )
    async def test_transport_failure_is_a_system_file_error(
        self,
        httpx_mock: HTTPXMock,
        retry_sleep: AsyncMock,
        error: Exception,
        name: str,
        mime_type: str,
    ) -> None:
        httpx_mock.add_exception(error, url=FILE_URL, is_reusable=True)
        file_info = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)

        with pytest.raises(AgentRuntimeError) as exc_info:
            await build_file_content_blocks_for(file_info)

        info = exc_info.value.error_info
        assert info.title == "Attachment could not be downloaded"
        assert info.category == UiPathErrorCategory.SYSTEM
        assert f"'{name}'" in info.detail
        assert type(error).__name__ in info.detail
        assert exc_info.value.__cause__ is error

    async def test_csv_declared_as_excel_is_sent_as_text_csv(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """Regression: a Windows uploader labels .csv as application/vnd.ms-excel.
        With the sanitized filename carrying no extension, OpenAI parsed the CSV
        text as a binary workbook and rejected it as corrupted (invalid_file).
        The block must carry text/csv while the filename stays sanitized."""
        content = b"Ticker,Price\r\nEM001,11.37\r\n"
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(
            url=FILE_URL,
            name="Factset_Output_20260923.csv",
            mime_type="application/vnd.ms-excel",
        )

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "text/csv"
        assert blocks[0]["extras"]["filename"] == "Factset-Output-20260923-csv"
        assert base64.b64decode(blocks[0]["base64"]) == content

    async def test_image_declared_as_octet_stream_becomes_image_block(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """The normalized type also drives the image/file block decision."""
        content = b"tiny image bytes"
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(
            url=FILE_URL, name="photo.png", mime_type="application/octet-stream"
        )

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "image"
        assert blocks[0]["mime_type"] == "image/png"

    async def test_tiff_declared_as_octet_stream_is_split_into_pages(
        self, httpx_mock: HTTPXMock
    ) -> None:
        tiff_bytes = _make_tiff(num_pages=2)
        httpx_mock.add_response(url=FILE_URL, content=tiff_bytes)
        file_info = FileInfo(
            url=FILE_URL, name="scan.tiff", mime_type="application/octet-stream"
        )

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 2
        assert all(block["type"] == "image" for block in blocks)

    async def test_correctly_labeled_file_is_unchanged(
        self, httpx_mock: HTTPXMock
    ) -> None:
        content = b"%PDF-1.4 tiny"
        httpx_mock.add_response(url=FILE_URL, content=content)
        file_info = FileInfo(
            url=FILE_URL, name="EOD Pricing_EM.pdf", mime_type="application/pdf"
        )

        blocks = await build_file_content_blocks_for(file_info)

        assert blocks[0]["mime_type"] == "application/pdf"
        assert blocks[0]["extras"]["filename"] == "EOD Pricing-EM-pdf"

    async def test_single_page_tiff_returns_one_png_block(
        self, httpx_mock: HTTPXMock
    ) -> None:
        tiff_bytes = _make_tiff(num_pages=1)
        httpx_mock.add_response(url=FILE_URL, content=tiff_bytes)
        file_info = FileInfo(url=FILE_URL, name="scan.tiff", mime_type="image/tiff")

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "image"
        assert blocks[0]["mime_type"] == "image/png"

    async def test_multi_page_tiff_returns_one_block_per_page(
        self, httpx_mock: HTTPXMock
    ) -> None:
        tiff_bytes = _make_tiff(num_pages=3)
        httpx_mock.add_response(url=FILE_URL, content=tiff_bytes)
        file_info = FileInfo(url=FILE_URL, name="doc.tiff", mime_type="image/tiff")

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 3
        for block in blocks:
            assert block["type"] == "image"
            assert block["mime_type"] == "image/png"

    async def test_tiff_x_tiff_mime_type_accepted(self, httpx_mock: HTTPXMock) -> None:
        tiff_bytes = _make_tiff(num_pages=1)
        httpx_mock.add_response(url=FILE_URL, content=tiff_bytes)
        file_info = FileInfo(url=FILE_URL, name="scan.tif", mime_type="image/x-tiff")

        blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 1
        assert blocks[0]["type"] == "image"

    async def test_tiff_rejects_exceeding_size_limit(
        self, httpx_mock: HTTPXMock
    ) -> None:
        tiff_bytes = _make_tiff(num_pages=1)
        httpx_mock.add_response(url=FILE_URL, content=tiff_bytes)
        file_info = FileInfo(url=FILE_URL, name="big.tiff", mime_type="image/tiff")

        with pytest.raises(AgentRuntimeError, match="exceeds"):
            await build_file_content_blocks_for(file_info, max_size=10)

    async def test_tiff_error_includes_filename(self, httpx_mock: HTTPXMock) -> None:
        tiff_bytes = _make_tiff(num_pages=1)
        httpx_mock.add_response(url=FILE_URL, content=tiff_bytes)
        file_info = FileInfo(url=FILE_URL, name="report.tiff", mime_type="image/tiff")

        with pytest.raises(AgentRuntimeError, match="report.tiff"):
            await build_file_content_blocks_for(file_info, max_size=10)

    async def test_tiff_that_cannot_be_decoded_is_a_user_file_error(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, content=b"not a tiff")
        file_info = FileInfo(url=FILE_URL, name="scan.tiff", mime_type="image/tiff")

        with pytest.raises(AgentRuntimeError) as exc_info:
            await build_file_content_blocks_for(file_info)

        info = exc_info.value.error_info
        assert info.title == "Attachment could not be read"
        assert info.category == UiPathErrorCategory.USER
        assert "'scan.tiff'" in info.detail

    @pytest.mark.parametrize("cut", [8, 40, 100])
    async def test_truncated_tiff_is_a_user_file_error(
        self, httpx_mock: HTTPXMock, cut: int
    ) -> None:
        tiff_bytes = _make_tiff(num_pages=2, width=16, height=16)
        httpx_mock.add_response(url=FILE_URL, content=tiff_bytes[:cut])
        file_info = FileInfo(url=FILE_URL, name="scan.tiff", mime_type="image/tiff")

        with pytest.raises(AgentRuntimeError) as exc_info:
            await build_file_content_blocks_for(file_info)

        info = exc_info.value.error_info
        assert info.title == "Attachment could not be read"
        assert info.category == UiPathErrorCategory.USER

    @pytest.mark.parametrize(
        "error",
        [
            TypeError("bad tag"),
            KeyError("compression"),
            SyntaxError("bad tag data"),
            ValueError("tile cannot extend outside image"),
            Image.DecompressionBombError("too many pixels"),
        ],
    )
    async def test_any_tiff_decode_failure_is_a_user_file_error(
        self, httpx_mock: HTTPXMock, error: Exception
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, content=_make_tiff())
        file_info = FileInfo(url=FILE_URL, name="scan.tiff", mime_type="image/tiff")

        with patch.object(Image, "open", side_effect=error):
            with pytest.raises(AgentRuntimeError) as exc_info:
                await build_file_content_blocks_for(file_info)

        info = exc_info.value.error_info
        assert info.title == "Attachment could not be read"
        assert info.category == UiPathErrorCategory.USER
        assert "'scan.tiff'" in info.detail
        assert exc_info.value.__cause__ is error

    async def test_tiff_decompression_bomb_is_a_user_file_error(
        self, httpx_mock: HTTPXMock
    ) -> None:
        bomb = io.BytesIO()
        Image.new("1", (20000, 20000)).save(bomb, format="TIFF", compression="group4")
        httpx_mock.add_response(url=FILE_URL, content=bomb.getvalue())
        file_info = FileInfo(url=FILE_URL, name="bomb.tiff", mime_type="image/tiff")

        with pytest.raises(AgentRuntimeError) as exc_info:
            await build_file_content_blocks_for(file_info)

        assert exc_info.value.error_info.title == "Attachment could not be read"
        assert isinstance(exc_info.value.__cause__, Image.DecompressionBombError)

    async def test_tiff_png_blocks_contain_valid_base64(
        self, httpx_mock: HTTPXMock
    ) -> None:
        tiff_bytes = _make_tiff(num_pages=1)
        httpx_mock.add_response(url=FILE_URL, content=tiff_bytes)
        file_info = FileInfo(url=FILE_URL, name="scan.tiff", mime_type="image/tiff")

        blocks = await build_file_content_blocks_for(file_info)

        png_bytes = base64.b64decode(blocks[0]["base64"])
        img = Image.open(io.BytesIO(png_bytes))
        assert img.format == "PNG"


@pytest.mark.parametrize(
    ("name", "mime_type", "expected"),
    [
        ("cv_harmful content.pdf", "application/pdf", "cv-harmful content-pdf"),
        ("notes.txt", "text/plain", "notes-txt"),
        ("scan.png", "image/png", None),
        ("fax.tif", "image/tiff", None),
        ("photo.jpg", "image/jpeg", None),
        ("photo.bmp", "image/bmp", None),
        ("photo.bmp", "image/x-ms-bmp", None),
        ("photo.bmp", "image/x-bmp", None),
        ("receipt.imgx", "image/png", None),
        ("photo.jpg", "application/pdf", "photo-jpg"),
        ("blob.bin", "application/octet-stream", "blob-bin"),
    ],
)
def test_file_part_filename_matches_what_is_sent(
    name: str, mime_type: str, expected: str | None
) -> None:
    assert file_part_filename(name, mime_type) == expected


def test_file_part_filename_keeps_its_keyword_names() -> None:
    assert file_part_filename(name="scan.png", mime_type="image/png") is None


_ATTACHMENT_ID = "7f2c1e44-0b3a-4a1e-9d55-2f9a1c3b8e10"


class TestAttachmentTags:
    """SDK-built blocks name the attachment they came from in ``extras``."""

    @pytest.mark.parametrize(
        "name,mime_type", [("cv.pdf", "application/pdf"), ("photo.png", "image/png")]
    )
    async def test_tags_a_block_built_from_an_attachment(
        self, httpx_mock: HTTPXMock, name: str, mime_type: str
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, content=b"bytes")
        file_info = FileInfo(
            url=FILE_URL, name=name, mime_type=mime_type, attachment_id=_ATTACHMENT_ID
        )

        (block,) = await build_file_content_blocks_for(file_info)

        extras: Any = block.get("extras")
        assert extras["uipath_attachment_id"] == _ATTACHMENT_ID
        assert extras["uipath_file_name"] == name
        assert block["id"] != _ATTACHMENT_ID

    async def test_leaves_a_block_without_an_attachment_untagged(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(url=FILE_URL, content=b"bytes")
        file_info = FileInfo(url=FILE_URL, name="photo.png", mime_type="image/png")

        (block,) = await build_file_content_blocks_for(file_info)

        assert "extras" not in block

    @pytest.mark.parametrize(
        ("name", "mime_type"),
        [("scan.tiff", "image/tiff"), ("scan.tif", ""), ("scan", "")],
    )
    async def test_tags_every_tiff_page_as_the_stored_tiff(
        self, name: str, mime_type: str
    ) -> None:
        file_info = FileInfo(
            url=FILE_URL, name=name, mime_type=mime_type, attachment_id=_ATTACHMENT_ID
        )
        tiff = _make_tiff(num_pages=2)
        with patch(_DOWNLOAD, streamed_download_base64(_b64(tiff))):
            blocks = await build_file_content_blocks_for(file_info)

        assert len(blocks) == 2
        for block in blocks:
            assert block["mime_type"] == "image/png"
            assert block.get("extras") == {
                "uipath_attachment_id": _ATTACHMENT_ID,
                "uipath_file_name": name,
                "uipath_file_mime_type": "image/tiff",
            }

    @pytest.mark.parametrize(
        ("name", "mime_type", "data"),
        [
            ("cv.pdf", "application/pdf", b"bytes"),
            ("photo.png", "image/png", b"bytes"),
            ("receipt.imgx", "", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16),
            ("scan", "", b"tiff"),
        ],
    )
    async def test_tags_never_reach_the_provider_payload(
        self, name: str, mime_type: str, data: bytes
    ) -> None:
        file_info = FileInfo(
            url=FILE_URL, name=name, mime_type=mime_type, attachment_id=_ATTACHMENT_ID
        )
        content = _make_tiff(num_pages=2) if data == b"tiff" else data
        with patch(_DOWNLOAD, streamed_download_base64(_b64(content))):
            blocks = await build_file_content_blocks_for(file_info)

        assert blocks
        for block in blocks:
            for api in ("chat/completions", "responses"):
                payload = json.dumps(convert_to_openai_data_block(dict(block), api=api))
                assert "uipath_" not in payload
                assert _ATTACHMENT_ID not in payload


class TestAcceptsOnlyPdfDocuments:
    """Built from the real provider classes, so a renamed or moved class fails here.

    None of the constructors below calls out or needs cloud credentials.
    """

    def test_chat_anthropic_subclass(self) -> None:
        from langchain_anthropic import ChatAnthropic

        class UiPathChatAnthropic(ChatAnthropic):
            pass

        model = UiPathChatAnthropic(model_name="claude-sonnet-4-6", api_key="k")  # type: ignore[call-arg]
        assert accepts_only_pdf_documents(model)

    def test_anthropic_on_vertex(self) -> None:
        from langchain_google_vertexai.model_garden import ChatAnthropicVertex

        class UiPathChatAnthropicVertex(ChatAnthropicVertex):
            pass

        model = UiPathChatAnthropicVertex(
            model_name="claude-sonnet-4-6", project="p", location="us-east5"
        )
        assert accepts_only_pdf_documents(model)

    def test_anthropic_on_bedrock(self) -> None:
        from langchain_aws.chat_models.anthropic import ChatAnthropicBedrock

        class UiPathChatAnthropicBedrock(ChatAnthropicBedrock):
            pass

        model = UiPathChatAnthropicBedrock(
            model="anthropic.claude-sonnet-4-5-20250929-v1:0", region_name="us-east-1"
        )
        assert accepts_only_pdf_documents(model)

    def test_bedrock_converse_accepts_other_documents(self) -> None:
        from langchain_aws import ChatBedrockConverse

        model = ChatBedrockConverse(
            model_id="anthropic.claude-sonnet-4-5-20250929-v1:0",
            region_name="us-east-1",
            aws_access_key_id="key",
            aws_secret_access_key="secret",
        )
        assert not accepts_only_pdf_documents(model)

    def test_other_models(self) -> None:
        from langchain_openai import ChatOpenAI

        assert not accepts_only_pdf_documents(ChatOpenAI(model="gpt-5.4", api_key="k"))
        assert not accepts_only_pdf_documents(object())


def _sniffed(mime_type: str, data: str, name: str = "file.imgx") -> str:
    return content_mime_type(mime_type, name, base64_head(data))


class TestContentMimeTypeForPdf:
    @pytest.mark.parametrize(
        "mime_type", ["application/octet-stream", "", "Application/Octet-Stream"]
    )
    def test_pdf_bytes_with_a_useless_type(self, mime_type: str) -> None:
        data = base64.b64encode(b"%PDF-1.7\n...").decode()
        assert _sniffed(mime_type, data) == "application/pdf"

    def test_declared_type_is_trusted(self) -> None:
        data = base64.b64encode(b"%PDF-1.7\n...").decode()
        assert _sniffed("text/csv", data) == "text/csv"

    def test_other_bytes(self) -> None:
        data = base64.b64encode(b"PK\x03\x04zip").decode()
        assert _sniffed("application/octet-stream", data) == "application/octet-stream"

    def test_short_or_invalid_data(self) -> None:
        assert _sniffed("application/octet-stream", "") == "application/octet-stream"
        assert _sniffed("application/octet-stream", "!!!") == (
            "application/octet-stream"
        )


class TestIsUnlabeledText:
    @pytest.mark.parametrize(
        "mime_type", ["application/octet-stream", "", "Application/Octet-Stream"]
    )
    def test_text_bytes_with_a_useless_type(self, mime_type: str) -> None:
        data = base64.b64encode(b"client\r\ndev tun\n\tremote vpn 1194\f").decode()
        assert is_unlabeled_text(mime_type, data)

    @pytest.mark.parametrize("mime_type", ["text/csv", "application/pdf"])
    def test_declared_type_is_trusted(self, mime_type: str) -> None:
        data = base64.b64encode(b"a,b\n").decode()
        assert not is_unlabeled_text(mime_type, data)

    def test_nul_bytes(self) -> None:
        data = base64.b64encode(b"client\x00dev tun\n").decode()
        assert not is_unlabeled_text("application/octet-stream", data)

    def test_control_heavy_bytes(self) -> None:
        data = base64.b64encode(b"\x01\x02\x03\x7fabcdefgh" * 10).decode()
        assert not is_unlabeled_text("application/octet-stream", data)

    def test_a_few_control_characters_are_tolerated(self) -> None:
        log = b"\x1b[31mERROR\x1b[0m disk full\x07\n" + b"x" * 200
        assert is_unlabeled_text("", base64.b64encode(log).decode())

    def test_utf16_with_a_bom(self) -> None:
        data = base64.b64encode("client\ndev tun\n".encode("utf-16")).decode()
        assert is_unlabeled_text("", data)

    def test_empty_or_invalid_data(self) -> None:
        assert not is_unlabeled_text("application/octet-stream", "")
        assert not is_unlabeled_text("application/octet-stream", "!!!")
        assert not is_unlabeled_text("application/octet-stream", "abc")


_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_IMAGE_HEADERS = [
    (_PNG, "image/png"),
    (b"\xff\xd8\xff\xe0\x00\x10JFIF\x00", "image/jpeg"),
    (b"GIF87a\x01\x00\x01\x00", "image/gif"),
    (b"GIF89a\x01\x00\x01\x00", "image/gif"),
    (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "image/webp"),
    (b"II*\x00\x08\x00\x00\x00", "image/tiff"),
    (b"MM\x00*\x00\x00\x00\x08", "image/tiff"),
]
_BIGTIFF_HEADERS = [
    (b"II+\x00\x08\x00\x00\x00", "image/tiff"),
    (b"MM\x00+\x00\x08\x00\x00", "image/tiff"),
]


class TestContentMimeTypeForImages:
    @pytest.mark.parametrize(
        "mime_type", ["application/octet-stream", "", "Application/Octet-Stream"]
    )
    @pytest.mark.parametrize(
        ("header", "expected"),
        [*_IMAGE_HEADERS, *_BIGTIFF_HEADERS, (_make_bmp()[:18], "image/bmp")],
    )
    def test_image_bytes_with_a_useless_type(
        self, mime_type: str, header: bytes, expected: str
    ) -> None:
        data = base64.b64encode(header + b"\x00" * 32).decode()
        assert _sniffed(mime_type, data) == expected

    @pytest.mark.parametrize("mime_type", ["image/png", "application/pdf"])
    def test_declared_type_is_trusted(self, mime_type: str) -> None:
        assert _sniffed(mime_type, base64.b64encode(_PNG).decode()) == mime_type

    def test_a_known_extension_keeps_its_type(self) -> None:
        data = base64.b64encode(_PNG).decode()
        assert _sniffed("", data, name="Budget.csv") == "text/csv"

    @pytest.mark.parametrize(
        "data",
        [
            b"RIFF\x24\x00\x00\x00WAVEfmt ",
            b"RIFF\x24\x00\x00\x00AVI LIST",
            b"client\r\ndev tun\n",
        ],
    )
    def test_other_bytes(self, data: bytes) -> None:
        encoded = base64.b64encode(data).decode()
        assert _sniffed("application/octet-stream", encoded) == (
            "application/octet-stream"
        )

    def test_empty_short_or_invalid_data(self) -> None:
        short = base64.b64encode(_PNG[:7]).decode()
        for data in ("", "!!!", "abc", short):
            assert _sniffed("", data) == ""


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


class TestContentMimeType:
    @pytest.mark.parametrize(
        ("mime_type", "name", "head", "expected"),
        [
            ("", "receipt.imgx", _PNG, "image/png"),
            ("application/octet-stream", "scan", b"II*\x00\x08\x00", "image/tiff"),
            ("", "scan", b"II+\x00\x08\x00\x00\x00", "image/tiff"),
            ("", "Budget.docx", b"%PDF-1.7\n", "application/pdf"),
            ("application/octet-stream", "photo.png", b"%PDF-1.7\n", "application/pdf"),
            ("", "Budget.docx", _PNG, _DOCX),
            ("", "receipt.imgx", b"\x7fELF\x02", ""),
            ("application/octet-stream", "blob.bin", b"", "application/octet-stream"),
            ("image/png", "scan.png", b"%PDF-1.7\n", "application/pdf"),
            ("image/tiff", "export.tif", b"%PDF-1.7\n", "application/pdf"),
            ("application/pdf", "export.bmp", b"%PDF-1.7\n", "application/pdf"),
            ("application/pdf", "export.bmp", _PNG, "image/png"),
            ("application/pdf", "report.pdf", _PNG, "application/pdf"),
            ("text/csv", "data.csv", _PNG, "text/csv"),
            ("image/png", "photo.bmp", _PNG, "image/png"),
            ("image/png", "photo.bmp", b"not an image", "image/png"),
            ("application/octet-stream", "photo.bmp", _PNG, "image/png"),
            ("image/tiff", "photo.imgx", _make_bmp()[:18], "image/bmp"),
            ("image/bmp", "photo.bmp", b"II*\x00\x08\x00", "image/tiff"),
            ("image/png", "photo.png", _PNG, "image/png"),
            ("image/png", "photo.png", b"not an image", "image/png"),
            ("text/plain; charset=utf-8", "a.ovpn", _PNG, "text/plain; charset=utf-8"),
            ("application/vnd.ms-excel", "Budget.csv", _PNG, "text/csv"),
        ],
    )
    def test_type(self, mime_type: str, name: str, head: bytes, expected: str) -> None:
        assert content_mime_type(mime_type, name, head) == expected

    @pytest.mark.parametrize(
        ("mime_type", "name", "head", "expected"),
        [
            ("image/png", "photo.png", b"\xff\xd8\xff\xe0", "image/jpeg"),
            ("image/png", "photo.png", b"II*\x00\x08\x00", "image/tiff"),
            ("image/png", "photo.png", _make_bmp()[:18], "image/bmp"),
            ("image/jpeg", "photo.jpg", _PNG, "image/png"),
            ("", "photo.png", b"GIF89a\x01\x00", "image/gif"),
        ],
    )
    def test_relabel_images(
        self, mime_type: str, name: str, head: bytes, expected: str
    ) -> None:
        assert content_mime_type(mime_type, name, head) == expected
        assert content_mime_type(mime_type, name, head, images=False) == (
            normalize_mime_type(mime_type, name)
        )


class TestMayBeImage:
    @pytest.mark.parametrize(
        ("mime_type", "name"),
        [
            ("", "x.imgx"),
            ("application/octet-stream", "x"),
            ("image/png", "x.pdf"),
            ("application/pdf", "photo.png"),
            ("text/plain", "photo.png"),
            ("image/bmp", "x"),
            ("", "scan.tif"),
        ],
    )
    def test_the_bytes_decide(self, mime_type: str, name: str) -> None:
        assert may_be_image(mime_type, name)

    @pytest.mark.parametrize(
        ("mime_type", "name"),
        [
            ("application/pdf", "a.pdf"),
            ("", "report.docx"),
            ("text/csv", "data.csv"),
        ],
    )
    def test_the_declared_type_or_extension_decides(
        self, mime_type: str, name: str
    ) -> None:
        assert not may_be_image(mime_type, name)


class TestImageMimeTypeAliases:
    @pytest.mark.parametrize(
        ("extension", "mime_type", "check"),
        [
            (
                extension,
                mime_type,
                is_tiff
                if fmt.mime_types[0] == "image/tiff"
                else is_bmp
                if fmt.mime_types[0] == "image/bmp"
                else is_image,
            )
            for fmt in IMAGE_FORMATS
            for extension in fmt.extensions
            for mime_type in fmt.mime_types
        ],
    )
    def test_every_alias_of_an_extension_is_recognized(
        self, extension: str, mime_type: str, check: Any
    ) -> None:
        name = f"file.{extension}"
        assert normalize_mime_type(mime_type, name) == mime_type
        assert check(mime_type)

    @pytest.mark.parametrize("content_typing", [True, False])
    async def test_jpeg_declared_as_image_jpg_is_sent_as_an_image(
        self, content_typing: bool, httpx_mock: HTTPXMock
    ) -> None:
        jpeg = io.BytesIO()
        Image.new("RGB", (2, 2)).save(jpeg, format="JPEG")
        file = FileInfo(url=FILE_URL, name="photo.jpg", mime_type="image/jpg")
        httpx_mock.add_response(url=FILE_URL, content=jpeg.getvalue())

        (block,) = await build_file_content_blocks_for(
            file, content_typing=content_typing
        )

        assert block["type"] == "image"
        assert block["mime_type"] == "image/jpeg"
        assert file.sent_mime_type == "image/jpeg"


class TestBmpSignature:
    @pytest.mark.parametrize(
        "head",
        [
            b"BM",
            b"BMW is a car maker, not a bitmap",
            b"BM" + b"\x00" * 12 + b"\x07\x00\x00\x00",
        ],
    )
    def test_text_starting_with_bm_is_not_a_bmp(self, head: bytes) -> None:
        assert content_mime_type("", "notes", head) == ""

    @pytest.mark.parametrize(
        ("name", "mime_type", "expected"),
        [
            ("photo.bmp", "image/x-ms-bmp", "image/x-ms-bmp"),
            ("photo.bmp", "application/octet-stream", "image/bmp"),
            ("photo.bmp", "image/png", "image/png"),
            ("photo.bmp", "image/tiff", "image/tiff"),
        ],
    )
    def test_extension_types_a_bmp(
        self, name: str, mime_type: str, expected: str
    ) -> None:
        assert normalize_mime_type(mime_type, name) == expected


class TestDecodeText:
    def test_utf8(self) -> None:
        assert decode_text(_b64("a,€\n".encode())) == "a,€\n"

    def test_utf8_bom_is_stripped(self) -> None:
        assert decode_text(_b64(b"\xef\xbb\xbfa,b\n")) == "a,b\n"

    def test_windows_1252_csv(self) -> None:
        data = "Gr\u00f6\u00dfe;99,90 \u20ac\n".encode("cp1252")
        assert decode_text(_b64(data)) == "Gr\u00f6\u00dfe;99,90 \u20ac\n"

    @pytest.mark.parametrize("encoding", ["utf-16", "utf-32"])
    def test_utf16_and_utf32_with_a_bom(self, encoding: str) -> None:
        # Python writes the byte-order mark for these codecs.
        assert decode_text(_b64("a,€\n".encode(encoding))) == "a,€\n"

    def test_utf16_without_a_bom_is_not_text(self) -> None:
        assert decode_text(_b64("a,b\n".encode("utf-16-le"))) is None

    def test_binary_is_not_text(self) -> None:
        png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
        assert decode_text(_b64(png)) is None

    def test_bytes_no_encoding_accepts(self) -> None:
        # 0x81 is undefined in Windows-1252 and invalid as a UTF-8 start byte.
        assert decode_text(_b64(b"\x81\x81")) is None


class TestIsText:
    @pytest.mark.parametrize(
        "mime_type",
        [
            "text/csv",
            "text/plain; charset=utf-8",
            "application/csv",
            "application/json",
            "application/xml",
            "application/ld+json",
            "application/atom+xml",
        ],
    )
    def test_text_formats(self, mime_type: str) -> None:
        assert is_text(mime_type)

    @pytest.mark.parametrize(
        "mime_type",
        [
            "application/pdf",
            "application/octet-stream",
            "",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ],
    )
    def test_other_formats(self, mime_type: str) -> None:
        assert not is_text(mime_type)


_DOWNLOAD = STREAM_DOWNLOAD

_CSV_DOCUMENT = {
    "type": "document",
    "source": {"type": "text", "media_type": "text/plain", "data": "a,b\n"},
    "title": "Budget.csv",
}


_OVPN = b"client\r\ndev tun\r\nproto udp\r\nremote vpn.example.com 1194\r\n"


class TestBuildFileContentBlocksForPdfOnlyModels:
    async def test_csv_becomes_a_text_document(self) -> None:
        file = FileInfo(url="https://blob/x", name="Budget.csv", mime_type="text/csv")
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"a,b\n"))):
            blocks = await build_file_content_blocks_for(file, pdf_only_documents=True)

        assert blocks == [_CSV_DOCUMENT]

    async def test_csv_labelled_application_csv_becomes_a_text_document(
        self,
    ) -> None:
        file = FileInfo(
            url="https://blob/x", name="Budget.csv", mime_type="application/csv"
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"a,b\n"))):
            blocks = await build_file_content_blocks_for(file, pdf_only_documents=True)

        assert blocks == [_CSV_DOCUMENT]

    async def test_binary_labelled_as_text_is_left_to_the_model(self) -> None:
        file = FileInfo(url="https://blob/x", name="notes", mime_type="text/plain")
        with patch(
            _DOWNLOAD, streamed_download_base64(_b64(b"\x89PNG\r\n\x1a\n\x00\x00"))
        ):
            blocks = await build_file_content_blocks_for(file, pdf_only_documents=True)

        assert blocks[0]["type"] == "file"

    async def test_default_still_sends_csv_as_file_block(self) -> None:
        file = FileInfo(url="https://blob/x", name="Budget.csv", mime_type="text/csv")
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"a,b\n"))):
            blocks = await build_file_content_blocks_for(file)

        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "text/csv"

    async def test_undecodable_text_is_left_to_the_model(self) -> None:
        file = FileInfo(url="https://blob/x", name="a.csv", mime_type="text/csv")
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"\x81\x81"))):
            blocks = await build_file_content_blocks_for(file, pdf_only_documents=True)

        assert blocks[0]["type"] == "file"

    async def test_other_formats_are_left_to_the_model(self) -> None:
        file = FileInfo(
            url="https://blob/x",
            name="a.xlsx",
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"PK\x03\x04"))):
            blocks = await build_file_content_blocks_for(file, pdf_only_documents=True)

        assert blocks[0]["type"] == "file"

    async def test_pdf_and_images_are_unchanged(self) -> None:
        pdf = FileInfo(url="https://blob/p", name="a.pdf", mime_type="application/pdf")
        png = FileInfo(url="https://blob/i", name="a.png", mime_type="image/png")
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"%PDF-1.7 ..."))):
            pdf_blocks = await build_file_content_blocks_for(
                pdf, pdf_only_documents=True
            )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"\x89PNG"))):
            png_blocks = await build_file_content_blocks_for(
                png, pdf_only_documents=True
            )

        assert pdf_blocks[0]["type"] == "file"
        assert pdf_blocks[0]["mime_type"] == "application/pdf"
        assert png_blocks[0]["type"] == "image"

    @pytest.mark.parametrize("pdf_only_documents", [True, False])
    async def test_pdf_with_mime_parameters_is_sent_as_pdf(
        self, pdf_only_documents: bool
    ) -> None:
        file = FileInfo(
            url="https://blob/x",
            name="inv.pdf",
            mime_type='application/pdf; name="inv.pdf"',
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"%PDF-1.7 ..."))):
            blocks = await build_file_content_blocks_for(
                file, pdf_only_documents=pdf_only_documents
            )

        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "application/pdf"

    async def test_image_with_mime_parameters_is_sent_as_image(self) -> None:
        file = FileInfo(
            url="https://blob/i", name="a.png", mime_type="image/png; charset=binary"
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"\x89PNG"))):
            blocks = await build_file_content_blocks_for(file, pdf_only_documents=True)

        assert blocks[0]["type"] == "image"
        assert blocks[0]["mime_type"] == "image/png"

    @pytest.mark.parametrize("pdf_only_documents", [True, False])
    async def test_unlabeled_pdf_is_sent_as_pdf(self, pdf_only_documents: bool) -> None:
        file = FileInfo(
            url="https://blob/x",
            name="DownloadRedirectURL",
            mime_type="application/octet-stream",
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"%PDF-1.4\n%binary"))):
            blocks = await build_file_content_blocks_for(
                file, pdf_only_documents=pdf_only_documents
            )

        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "application/pdf"

    @pytest.mark.parametrize("name", ["Budget.docx", "Budget.xlsx", "report.txt"])
    @pytest.mark.parametrize("pdf_only_documents", [True, False])
    async def test_unlabeled_pdf_with_another_extension_is_sent_as_pdf(
        self, name: str, pdf_only_documents: bool
    ) -> None:
        file = FileInfo(
            url="https://blob/x", name=name, mime_type="application/octet-stream"
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"%PDF-1.4\n%binary"))):
            blocks = await build_file_content_blocks_for(
                file, pdf_only_documents=pdf_only_documents
            )

        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "application/pdf"

    async def test_unlabeled_file_keeps_its_extension_type_when_not_a_pdf(
        self,
    ) -> None:
        file = FileInfo(
            url="https://blob/x",
            name="Budget.docx",
            mime_type="application/octet-stream",
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"PK\x03\x04docx"))):
            blocks = await build_file_content_blocks_for(file)

        assert blocks[0]["mime_type"] == (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )

    @pytest.mark.parametrize("mime_type", ["", "application/octet-stream"])
    async def test_unlabeled_text_is_sent_as_text_plain(self, mime_type: str) -> None:
        file = FileInfo(url="https://blob/x", name="client.ovpn", mime_type=mime_type)
        with patch(_DOWNLOAD, streamed_download_base64(_b64(_OVPN))):
            blocks = await build_file_content_blocks_for(file)

        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "text/plain"

    @pytest.mark.parametrize("mime_type", ["", "application/octet-stream"])
    async def test_unlabeled_text_becomes_a_text_document(self, mime_type: str) -> None:
        file = FileInfo(url="https://blob/x", name="client.ovpn", mime_type=mime_type)
        with patch(_DOWNLOAD, streamed_download_base64(_b64(_OVPN))):
            blocks = await build_file_content_blocks_for(file, pdf_only_documents=True)

        assert blocks == [
            {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": "text/plain",
                    "data": _OVPN.decode(),
                },
                "title": "client.ovpn",
            }
        ]

    async def test_unlabeled_text_keeps_its_extension_type(self) -> None:
        file = FileInfo(
            url="https://blob/x",
            name="Budget.docx",
            mime_type="application/octet-stream",
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"plain words"))):
            blocks = await build_file_content_blocks_for(file)

        assert blocks[0]["mime_type"] == (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )

    @pytest.mark.parametrize("mime_type", ["", "application/octet-stream"])
    @pytest.mark.parametrize("pdf_only_documents", [True, False])
    @pytest.mark.parametrize(("header", "expected"), _IMAGE_HEADERS[:-2])
    async def test_unlabeled_image_is_sent_as_an_image(
        self, mime_type: str, pdf_only_documents: bool, header: bytes, expected: str
    ) -> None:
        file = FileInfo(
            url="https://blob/x",
            name="receipt.imgx",
            mime_type=mime_type,
            attachment_id=_ATTACHMENT_ID,
        )
        data = _b64(header + b"\x00" * 32)
        with patch(_DOWNLOAD, streamed_download_base64(data)):
            blocks = await build_file_content_blocks_for(
                file, pdf_only_documents=pdf_only_documents
            )

        assert len(blocks) == 1
        assert blocks[0]["type"] == "image"
        assert blocks[0]["mime_type"] == expected
        assert blocks[0]["base64"] == data
        extras: Any = blocks[0].get("extras")
        assert extras["uipath_attachment_id"] == _ATTACHMENT_ID

    @pytest.mark.parametrize("mime_type", ["", "application/octet-stream"])
    @pytest.mark.parametrize("name", ["receipt-tiff.imgx", "scan"])
    async def test_unlabeled_tiff_is_sent_as_png_pages(
        self, mime_type: str, name: str
    ) -> None:
        file = FileInfo(url="https://blob/x", name=name, mime_type=mime_type)
        tiff = _make_tiff(num_pages=3)
        with patch(_DOWNLOAD, streamed_download_base64(_b64(tiff))) as download:
            blocks = await build_file_content_blocks_for(file)

        download.assert_called_once()
        assert len(blocks) == 3
        for block in blocks:
            assert block["type"] == "image"
            assert block["mime_type"] == "image/png"
            assert Image.open(io.BytesIO(base64.b64decode(block["base64"]))).format == (
                "PNG"
            )

    async def test_jpeg_declared_and_named_as_png_is_sent_as_jpeg(self) -> None:
        file = FileInfo(url="https://blob/x", name="photo.png", mime_type="image/png")
        jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 16
        with patch(_DOWNLOAD, streamed_download_base64(_b64(jpeg))):
            blocks = await build_file_content_blocks_for(file)

        assert blocks[0]["type"] == "image"
        assert blocks[0]["mime_type"] == "image/jpeg"
        assert file.sent_mime_type == "image/jpeg"

    async def test_tiff_named_as_png_is_sent_as_png_pages(self) -> None:
        file = FileInfo(url="https://blob/x", name="photo.png", mime_type="image/png")
        with patch(_DOWNLOAD, streamed_download_base64(_b64(_make_tiff(num_pages=2)))):
            blocks = await build_file_content_blocks_for(file)

        assert [block["mime_type"] for block in blocks] == ["image/png"] * 2

    async def test_mislabeled_image_is_kept_without_content_typing(self) -> None:
        file = FileInfo(url="https://blob/x", name="photo.png", mime_type="image/png")
        jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 16
        with patch(_DOWNLOAD, streamed_download_base64(_b64(jpeg))):
            blocks = await build_file_content_blocks_for(file, content_typing=False)

        assert blocks[0]["mime_type"] == "image/png"

    @pytest.mark.parametrize(
        "mime_type", ["", "application/octet-stream", "application/pdf"]
    )
    @pytest.mark.parametrize(
        "name", ["scan.tif", "scan.tiff", "export.tif", "export.bmp"]
    )
    async def test_a_pdf_named_like_an_image_is_sent_as_a_pdf(
        self, mime_type: str, name: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)
        httpx_mock.add_response(url=FILE_URL, content=b"%PDF-1.7\n%binary")

        (block,) = await build_file_content_blocks_for(file)

        assert len(httpx_mock.get_requests()) == 1
        assert block["type"] == "file"
        assert block["mime_type"] == "application/pdf"
        assert file.sent_mime_type == "application/pdf"

    @pytest.mark.parametrize("name", ["photo.bmp", "photo.tif", "photo.tiff"])
    async def test_a_png_with_a_stale_image_extension_is_sent_as_a_png(
        self, name: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(
            url=FILE_URL, name=name, mime_type="image/png", attachment_id=_ATTACHMENT_ID
        )
        httpx_mock.add_response(url=FILE_URL, content=_PNG + b"\x00" * 32)

        (block,) = await build_file_content_blocks_for(file)

        assert len(httpx_mock.get_requests()) == 1
        assert block["type"] == "image"
        assert block["mime_type"] == "image/png"
        assert base64.b64decode(block["base64"]).startswith(b"\x89PNG")
        assert file.sent_mime_type == "image/png"
        assert block.get("extras") == {
            "uipath_attachment_id": _ATTACHMENT_ID,
            "uipath_file_name": name,
        }

    @pytest.mark.parametrize("name", ["photo", "photo.imgx", "photo.tif"])
    @pytest.mark.parametrize("mime_type", ["image/tiff", "image/x-tiff"])
    async def test_a_bmp_declared_as_a_tiff_is_sent_as_a_bmp(
        self, name: str, mime_type: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(
            url=FILE_URL, name=name, mime_type=mime_type, attachment_id=_ATTACHMENT_ID
        )
        httpx_mock.add_response(url=FILE_URL, content=_make_bmp())

        (block,) = await build_file_content_blocks_for(file)

        assert len(httpx_mock.get_requests()) == 1
        assert file.sent_mime_type == "image/bmp"
        assert block["mime_type"] == "image/png"
        assert block.get("extras") == {
            "uipath_attachment_id": _ATTACHMENT_ID,
            "uipath_file_name": name,
            "uipath_file_mime_type": "image/bmp",
        }

    @pytest.mark.parametrize("name", ["data.csv", "data.CSV", "pii_masked_data.csv"])
    async def test_a_csv_declared_as_excel_is_sent_as_csv(
        self, name: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(url=FILE_URL, name=name, mime_type="application/vnd.ms-excel")
        httpx_mock.add_response(url=FILE_URL, content=b"a,b\n1,2\n")

        (block,) = await build_file_content_blocks_for(file)

        assert block["type"] == "file"
        assert block["mime_type"] == "text/csv"
        assert file.sent_mime_type == "text/csv"

    async def test_an_xlsx_declared_as_plain_text_is_sent_as_a_spreadsheet(
        self, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(url=FILE_URL, name="report.xlsx", mime_type="text/plain")
        httpx_mock.add_response(url=FILE_URL, content=b"PK\x03\x04")

        (block,) = await build_file_content_blocks_for(file)

        assert block["mime_type"] == (
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    @pytest.mark.parametrize("mime_type", ["", "application/octet-stream"])
    async def test_unlabeled_tiff_named_like_one_is_streamed(
        self, mime_type: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(
            url=FILE_URL,
            name="scan.tif",
            mime_type=mime_type,
            attachment_id=_ATTACHMENT_ID,
        )
        httpx_mock.add_response(url=FILE_URL, content=_make_tiff(num_pages=2))

        blocks = await build_file_content_blocks_for(file)

        assert len(httpx_mock.get_requests()) == 1
        assert file.sent_mime_type == "image/tiff"
        assert [block["mime_type"] for block in blocks] == ["image/png", "image/png"]
        assert all(
            block["extras"]["uipath_file_mime_type"] == "image/tiff" for block in blocks
        )

    @pytest.mark.parametrize(
        ("name", "mime_type"),
        [
            ("photo.bmp", "image/bmp"),
            ("photo.bmp", "image/x-bmp"),
            ("photo.bmp", "image/x-ms-bmp"),
            ("photo.imgx", "image/bmp"),
        ],
    )
    async def test_labeled_bmp_is_streamed_as_a_png(
        self, name: str, mime_type: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)
        httpx_mock.add_response(url=FILE_URL, content=_make_bmp())

        (block,) = await build_file_content_blocks_for(file)

        assert len(httpx_mock.get_requests()) == 1
        assert file.sent_mime_type in {"image/bmp", "image/x-bmp", "image/x-ms-bmp"}
        assert block["type"] == "image"
        assert block["mime_type"] == "image/png"
        assert base64.b64decode(block["base64"]).startswith(b"\x89PNG")

    @pytest.mark.parametrize(
        ("name", "mime_type"),
        [
            ("photo", ""),
            ("photo.bmp", ""),
            ("photo.bmp", "application/octet-stream"),
            ("photo.imgx", "application/octet-stream"),
            ("photo.png", "image/png"),
        ],
    )
    async def test_bmp_found_only_by_its_bytes_is_sent_as_a_png(
        self, name: str, mime_type: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)
        httpx_mock.add_response(url=FILE_URL, content=_make_bmp())

        (block,) = await build_file_content_blocks_for(file)

        assert file.sent_mime_type == "image/bmp"
        assert block["mime_type"] == "image/png"
        assert base64.b64decode(block["base64"]).startswith(b"\x89PNG")

    @pytest.mark.parametrize(
        "mime_type", ["application/octet-stream", "application/pdf"]
    )
    async def test_pdf_named_like_a_bmp_is_sent_as_a_pdf(
        self, mime_type: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(url=FILE_URL, name="export.bmp", mime_type=mime_type)
        httpx_mock.add_response(url=FILE_URL, content=b"%PDF-1.7\n%binary")

        (block,) = await build_file_content_blocks_for(file)

        assert block["type"] == "file"
        assert block["mime_type"] == "application/pdf"
        assert file.sent_mime_type == "application/pdf"

    async def test_png_named_like_a_bmp_keeps_its_declared_type(
        self, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(
            url=FILE_URL,
            name="photo.bmp",
            mime_type="image/png",
            attachment_id=_ATTACHMENT_ID,
        )
        png = io.BytesIO()
        Image.new("RGB", (2, 2)).save(png, format="PNG")
        httpx_mock.add_response(url=FILE_URL, content=png.getvalue())

        (block,) = await build_file_content_blocks_for(file)

        assert file.sent_mime_type == "image/png"
        assert block["type"] == "image"
        assert block["mime_type"] == "image/png"
        assert "uipath_file_mime_type" not in block["extras"]

    async def test_bmp_is_kept_without_content_typing(
        self, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(url=FILE_URL, name="photo.png", mime_type="image/png")
        httpx_mock.add_response(url=FILE_URL, content=_make_bmp())

        (block,) = await build_file_content_blocks_for(file, content_typing=False)

        assert block["mime_type"] == "image/png"
        assert base64.b64decode(block["base64"]).startswith(b"BM")

    @pytest.mark.parametrize(
        ("name", "mime_type"),
        [("photo.bmp", "image/bmp"), ("photo", ""), ("photo.png", "image/png")],
    )
    async def test_bmp_that_does_not_decode_is_a_user_file_error(
        self, name: str, mime_type: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)
        httpx_mock.add_response(url=FILE_URL, content=_make_bmp(16, 16)[:60])

        with pytest.raises(AgentRuntimeError) as exc_info:
            await build_file_content_blocks_for(file)

        info = exc_info.value.error_info
        assert info.title == "Attachment could not be read"
        assert info.category == UiPathErrorCategory.USER
        assert f"'{name}' is not a valid BMP image" in info.detail

    @pytest.mark.parametrize("content_typing", [True, False])
    @pytest.mark.parametrize(
        ("name", "mime_type"),
        [
            ("notes.bmp", "application/octet-stream"),
            ("notes.bmp", ""),
            ("scan.tif", ""),
        ],
    )
    async def test_unlabeled_text_named_like_a_bmp_or_tiff_is_sent_as_text(
        self, name: str, mime_type: str, content_typing: bool, httpx_mock: HTTPXMock
    ) -> None:
        content = "Meeting notes\nItem one, café\n".encode()
        file = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)
        httpx_mock.add_response(url=FILE_URL, content=content)

        with patch.object(Image, "open") as image_open:
            (block,) = await build_file_content_blocks_for(
                file, content_typing=content_typing
            )

        image_open.assert_not_called()
        assert len(httpx_mock.get_requests()) == 1
        assert block["type"] == "file"
        assert block["mime_type"] == "text/plain"
        assert base64.b64decode(block["base64"]) == content
        assert file.sent_mime_type == "text/plain"

    async def test_unlabeled_text_named_like_a_bmp_is_a_text_document(
        self, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(
            url=FILE_URL, name="notes.bmp", mime_type="application/octet-stream"
        )
        httpx_mock.add_response(url=FILE_URL, content=b"Meeting notes\n")

        (block,) = await build_file_content_blocks_for(file, pdf_only_documents=True)

        assert block == {
            "type": "document",
            "source": {
                "type": "text",
                "media_type": "text/plain",
                "data": "Meeting notes\n",
            },
            "title": "notes.bmp",
        }

    @pytest.mark.parametrize("content_typing", [True, False])
    @pytest.mark.parametrize(
        ("name", "mime_type", "filename"),
        [
            ("notes.bmp", "application/octet-stream", "notes-bmp"),
            ("notes.bmp", "", "notes-bmp"),
            ("notes.bmp", " ", "notes-bmp"),
            ("scan.tif", "", "scan-tif"),
        ],
    )
    async def test_unlabeled_binary_named_like_a_bmp_or_tiff_is_sent_as_a_file(
        self,
        name: str,
        mime_type: str,
        filename: str,
        content_typing: bool,
        httpx_mock: HTTPXMock,
    ) -> None:
        content = b"\x00\x01garbage" * 4
        file = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)
        httpx_mock.add_response(url=FILE_URL, content=content)

        with patch.object(Image, "open") as image_open:
            (block,) = await build_file_content_blocks_for(
                file, content_typing=content_typing
            )

        image_open.assert_not_called()
        assert block["type"] == "file"
        assert block["mime_type"] == "application/octet-stream"
        assert block["extras"]["filename"] == filename
        assert base64.b64decode(block["base64"]) == content
        assert file.sent_mime_type == "application/octet-stream"

    @pytest.mark.parametrize(
        ("name", "mime_type"),
        [("photo.bmp", "image/bmp"), ("photo", ""), ("photo.png", "image/png")],
    )
    async def test_tags_the_bmp_png_as_the_stored_bmp(
        self, name: str, mime_type: str, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(
            url=FILE_URL, name=name, mime_type=mime_type, attachment_id=_ATTACHMENT_ID
        )
        httpx_mock.add_response(url=FILE_URL, content=_make_bmp())

        (block,) = await build_file_content_blocks_for(file)

        assert block["mime_type"] == "image/png"
        assert block.get("extras") == {
            "uipath_attachment_id": _ATTACHMENT_ID,
            "uipath_file_name": name,
            "uipath_file_mime_type": "image/bmp",
        }

    async def test_labeled_tiff_is_sent_as_png_pages(
        self, httpx_mock: HTTPXMock
    ) -> None:
        file = FileInfo(url=FILE_URL, name="scan.imgx", mime_type="image/tiff")
        httpx_mock.add_response(url=FILE_URL, content=_make_tiff(num_pages=2))

        blocks = await build_file_content_blocks_for(file)

        assert len(httpx_mock.get_requests()) == 1
        assert [block["mime_type"] for block in blocks] == ["image/png"] * 2

    async def test_unlabeled_tiff_that_does_not_decode_is_a_file_error(self) -> None:
        file = FileInfo(url="https://blob/x", name="scan.imgx", mime_type="")
        with patch(
            _DOWNLOAD, streamed_download_base64(_b64(b"II*\x00garbage-after-the-magic"))
        ):
            with pytest.raises(AgentRuntimeError) as exc_info:
                await build_file_content_blocks_for(file)

        info = exc_info.value.error_info
        assert info.title == "Attachment could not be read"
        assert "'scan.imgx' is not a valid TIFF image" in info.detail

    @pytest.mark.parametrize("content_typing", [True, False])
    @pytest.mark.parametrize(
        "content", [b"plain text, not an image\n", b"\x00\x01garbage" * 4]
    )
    @pytest.mark.parametrize(
        ("name", "mime_type", "kind"),
        [
            ("notes.bmp", "image/bmp", "BMP"),
            ("x.imgx", "image/bmp", "BMP"),
            ("scan.tif", "image/tiff", "TIFF"),
            ("scan.imgx", "image/tiff", "TIFF"),
        ],
    )
    async def test_an_image_by_its_declared_type_alone_is_not_opened(
        self,
        name: str,
        mime_type: str,
        kind: str,
        content: bytes,
        content_typing: bool,
        httpx_mock: HTTPXMock,
    ) -> None:
        file = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)
        httpx_mock.add_response(url=FILE_URL, content=content)

        with patch.object(Image, "open") as image_open:
            with pytest.raises(AgentRuntimeError) as exc_info:
                await build_file_content_blocks_for(file, content_typing=content_typing)

        image_open.assert_not_called()
        assert len(httpx_mock.get_requests()) == 1
        info = exc_info.value.error_info
        assert info.title == "Attachment could not be read"
        assert info.category == UiPathErrorCategory.USER
        assert f"'{name}' is not a valid {kind} image" in info.detail

    @pytest.mark.parametrize(
        ("name", "mime_type"),
        [("scan.tif", "image/tiff"), ("scan.tif", ""), ("photo.png", "image/png")],
    )
    async def test_a_bigtiff_is_sent_as_png_pages(
        self, name: str, mime_type: str, httpx_mock: HTTPXMock
    ) -> None:
        big_tiff = io.BytesIO()
        Image.new("RGB", (2, 2)).save(big_tiff, format="TIFF", big_tiff=True)
        file = FileInfo(url=FILE_URL, name=name, mime_type=mime_type)
        httpx_mock.add_response(url=FILE_URL, content=big_tiff.getvalue())

        blocks = await build_file_content_blocks_for(file)

        assert len(httpx_mock.get_requests()) == 1
        assert file.sent_mime_type == "image/tiff"
        assert [block["mime_type"] for block in blocks] == ["image/png"]
        assert base64.b64decode(blocks[0]["base64"]).startswith(b"\x89PNG")

    async def test_an_image_declared_as_a_tiff_is_converted_without_content_typing(
        self, httpx_mock: HTTPXMock
    ) -> None:
        png = io.BytesIO()
        Image.new("RGB", (2, 2)).save(png, format="PNG")
        file = FileInfo(url=FILE_URL, name="scan.tif", mime_type="image/tiff")
        httpx_mock.add_response(url=FILE_URL, content=png.getvalue())

        blocks = await build_file_content_blocks_for(file, content_typing=False)

        assert file.sent_mime_type == "image/tiff"
        assert [block["mime_type"] for block in blocks] == ["image/png"]

    async def test_unlabeled_image_keeps_its_extension_type(self) -> None:
        file = FileInfo(
            url="https://blob/x",
            name="Budget.docx",
            mime_type="application/octet-stream",
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(_PNG + b"\x00" * 32))):
            blocks = await build_file_content_blocks_for(file)

        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )

    @pytest.mark.parametrize("mime_type", ["", "application/octet-stream"])
    @pytest.mark.parametrize("pdf_only_documents", [True, False])
    async def test_unlabeled_binary_stays_octet_stream(
        self, mime_type: str, pdf_only_documents: bool
    ) -> None:
        file = FileInfo(url="https://blob/x", name="blob.bin", mime_type=mime_type)
        with patch(
            _DOWNLOAD, streamed_download_base64(_b64(b"\x7fELF\x02\x01\x01\x00\x00"))
        ):
            blocks = await build_file_content_blocks_for(
                file, pdf_only_documents=pdf_only_documents
            )

        assert blocks[0]["type"] == "file"
        assert blocks[0]["mime_type"] == "application/octet-stream"

    async def test_text_document_reaches_anthropic_unchanged(self) -> None:
        from langchain_anthropic.chat_models import _format_messages

        _, formatted = _format_messages([await self._csv_message()], model=None)

        assert formatted[0]["content"][1] == _CSV_DOCUMENT

    async def test_text_document_reaches_vertex_anthropic_unchanged(self) -> None:
        from langchain_google_vertexai._anthropic_utils import (
            _format_messages_anthropic,
        )

        _, formatted = _format_messages_anthropic(
            [await self._csv_message()], project="p"
        )

        assert _CSV_DOCUMENT in formatted[0]["content"]

    async def _csv_message(self) -> HumanMessage:
        file = FileInfo(url="https://blob/x", name="Budget.csv", mime_type="text/csv")
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"a,b\n"))):
            blocks = await build_file_content_blocks_for(file, pdf_only_documents=True)
        content: list[Any] = [{"type": "text", "text": "Sum it"}, *blocks]
        return HumanMessage(content=content)


class TestAttachmentTagsForPdfOnlyModels:
    """The blocks built for a PDF-only model keep the attachment tags of main."""

    @pytest.mark.parametrize(
        "name,mime_type,data,block_type",
        [
            ("DownloadRedirectURL", "application/octet-stream", b"%PDF-1.4\n", "file"),
            ("inv.pdf", 'application/pdf; name="inv.pdf"', b"%PDF-1.4\n", "file"),
            ("photo.png", "image/png; charset=binary", b"\x89PNG", "image"),
            ("notes", "text/plain", b"\x00\x01binary", "file"),
            ("f.xlsx", "application/vnd.ms-excel", b"PK\x03\x04", "file"),
        ],
    )
    async def test_file_and_image_blocks_are_tagged(
        self, name: str, mime_type: str, data: bytes, block_type: str
    ) -> None:
        file = FileInfo(
            url="https://blob/x",
            name=name,
            mime_type=mime_type,
            attachment_id=_ATTACHMENT_ID,
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(data))):
            (block,) = await build_file_content_blocks_for(
                file, pdf_only_documents=True
            )

        assert block["type"] == block_type
        extras: Any = block.get("extras")
        assert extras["uipath_attachment_id"] == _ATTACHMENT_ID
        assert extras["uipath_file_name"] == name

    async def test_text_document_is_untagged(self) -> None:
        """Claude clients send it as is, and the provider rejects unknown fields."""
        file = FileInfo(
            url="https://blob/x",
            name="Budget.csv",
            mime_type="text/csv",
            attachment_id=_ATTACHMENT_ID,
        )
        with patch(_DOWNLOAD, streamed_download_base64(_b64(b"a,b\n"))):
            blocks = await build_file_content_blocks_for(file, pdf_only_documents=True)

        assert blocks == [_CSV_DOCUMENT]

    async def test_tags_never_reach_the_anthropic_payload(self) -> None:
        from langchain_anthropic.chat_models import _format_messages

        content: list[Any] = [{"type": "text", "text": "Sum them"}]
        for name, mime_type, data in [
            ("Budget.csv", "text/csv", b"a,b\n"),
            ("inv.pdf", "application/pdf", b"%PDF-1.4\n"),
            ("photo.png", "image/png", b"\x89PNG"),
        ]:
            file = FileInfo(
                url="https://blob/x",
                name=name,
                mime_type=mime_type,
                attachment_id=_ATTACHMENT_ID,
            )
            with patch(_DOWNLOAD, streamed_download_base64(_b64(data))):
                content += await build_file_content_blocks_for(
                    file, pdf_only_documents=True
                )

        _, formatted = _format_messages([HumanMessage(content=content)], model=None)

        payload = json.dumps(formatted)
        assert "uipath_" not in payload
        assert _ATTACHMENT_ID not in payload
