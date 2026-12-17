"""Utility functions for multimodal file handling."""

import asyncio
import base64
import codecs
import io
import logging
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx
from langchain_core.messages import DataContentBlock
from uipath._utils._ssl_context import get_httpx_client_kwargs

from .types import (
    BMP_MIME_TYPES,
    IMAGE_FORMATS,
    IMAGE_MIME_TYPES,
    TIFF_MIME_TYPES,
)

logger = logging.getLogger(__name__)


class FileTooLargeError(ValueError):
    """A file exceeds the size limit for LLM payloads."""


def sanitize_filename(filename: str) -> str:
    """Sanitize a filename to conform to provider document naming requirements.

    Bedrock only allows: alphanumeric characters, whitespace, hyphens,
    parentheses, and square brackets. No consecutive whitespace allowed.
    """
    if not filename or filename.isspace():
        return "document"

    sanitized = re.sub(r"[^a-zA-Z0-9\s\-\(\)\[\]]", "-", filename)
    sanitized = re.sub(r"\s+", " ", sanitized)
    sanitized = re.sub(r"-+", "-", sanitized)
    sanitized = sanitized.strip(" -")

    return sanitized if sanitized else "document"


_XLS_MIME = "application/vnd.ms-excel"
_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"

# Canonical MIME type per file extension (first entry), followed by aliases that
# are equally acceptable. Curated on purpose: ``mimetypes.guess_type`` consults
# the OS registry on Windows and reports ``.csv`` as ``application/vnd.ms-excel``
# when Excel is installed, which is exactly the mislabel this table repairs.
_EXTENSION_MIME_TYPES: dict[str, tuple[str, ...]] = {
    # Spreadsheets and delimited text
    "csv": ("text/csv", "application/csv"),
    "tsv": ("text/tab-separated-values", "text/tsv"),
    "xls": (_XLS_MIME,),
    "xlsx": (_XLSX_MIME,),
    # Documents
    "pdf": ("application/pdf",),
    "doc": ("application/msword",),
    "docx": (_DOCX_MIME,),
    "ppt": ("application/vnd.ms-powerpoint",),
    "pptx": (_PPTX_MIME,),
    "rtf": ("application/rtf", "text/rtf"),
    # Text
    "txt": ("text/plain",),
    "md": ("text/markdown", "text/x-markdown"),
    "json": ("application/json",),
    "xml": ("application/xml", "text/xml"),
    "html": ("text/html",),
    "htm": ("text/html",),
    # Images
    **{ext: fmt.mime_types for fmt in IMAGE_FORMATS for ext in fmt.extensions},
}


_MISLABELS: frozenset[tuple[str, str]] = frozenset(
    {
        (_XLS_MIME, "csv"),
        (_XLS_MIME, "tsv"),
        (_XLS_MIME, "xlsx"),
        ("text/plain", "xlsx"),
    }
)

# Declared types that say nothing about the content, so the bytes decide.
_UNLABELED_MIME_TYPES: frozenset[str] = frozenset({"", "application/octet-stream"})


def base_mime_type(mime_type: str) -> str:
    """The MIME type without its parameters, lowercased.

    ``application/pdf; name="inv.pdf"`` is ``application/pdf``.
    """
    return (mime_type or "").split(";", 1)[0].strip().lower()


def _file_extension(filename: str) -> str:
    """Return the lower-cased extension of ``filename`` without the dot, or ``""``."""
    name = (filename or "").strip()
    if "." not in name:
        return ""
    ext = name.rsplit(".", 1)[1].strip().lower()
    return ext if ext.isalnum() else ""


def normalize_mime_type(mime_type: str, filename: str) -> str:
    """Return the MIME type of ``filename`` from its declared type and extension.

    The declared type wins, with its parameters, when it names a type. The
    extension types a file declared with no useful type. It also repairs the
    mislabels uploaders are known to make: Windows clients label ``.csv`` as
    ``application/vnd.ms-excel`` (the registry mapping when Excel is installed),
    and providers then parse the CSV as a corrupt legacy workbook. The sanitized
    filename cannot compensate later because it no longer carries an extension.
    An unknown extension leaves the declared value untouched.

    The bytes are not read here; see :func:`content_mime_type`.
    """
    declared = (mime_type or "").strip()
    extension = _file_extension(filename)
    accepted = _EXTENSION_MIME_TYPES.get(extension)
    if not accepted:
        return declared
    if is_unlabeled(declared) or (base_mime_type(declared), extension) in _MISLABELS:
        return accepted[0]
    return declared


def is_pdf(mime_type: str) -> bool:
    """Check if the MIME type represents a PDF document."""
    return base_mime_type(mime_type) == "application/pdf"


_PDF_SIGNATURE = b"%PDF-"


# Enough leading bytes for every signature below.
CONTENT_HEAD_BYTES = 18


def is_unlabeled(mime_type: str) -> bool:
    """True when the declared type says nothing about the content."""
    return base_mime_type(mime_type) in _UNLABELED_MIME_TYPES


def may_be_image(mime_type: str, filename: str) -> bool:
    """True when a file's first bytes decide whether it is an image.

    That is a file declared with no useful type and no known extension, one
    declared as an image, or one with an image extension: a signature decides
    the type of these (:func:`content_mime_type`).
    """
    normalized = normalize_mime_type(mime_type, filename)
    return (
        is_unlabeled(normalized)
        or _is_image_type(normalized)
        or _is_image_type(normalize_mime_type("", filename))
    )


def content_mime_type(
    mime_type: str,
    filename: str,
    head: bytes,
    *,
    images: bool = True,
) -> str:
    """The type a file really is, from its first bytes, its declared type and its name.

    A signature in ``head`` decides the type of a file declared with no useful
    type and no known extension, of one declared as an image, and of one with an
    image extension. A PDF signature also decides for any file declared with no
    useful type, and a PDF is not an image. A signature never overrides another
    declared type, or the extension of a file declared with no useful type.
    Without a signature, or with an empty ``head``, the type is
    :func:`normalize_mime_type`. ``head`` is the first :data:`CONTENT_HEAD_BYTES`
    bytes, or the whole file. Text is not decided here: it needs the whole file
    (:func:`is_unlabeled_text`). Without ``images`` only the PDF signature of a
    file declared with no useful type is read.
    """
    normalized = normalize_mime_type(mime_type, filename)
    if not images:
        if is_unlabeled(mime_type) and head.startswith(_PDF_SIGNATURE):
            return "application/pdf"
        return normalized
    signature_type = _signature_type(head)
    if signature_type and (
        may_be_image(mime_type, filename)
        or (signature_type == "application/pdf" and is_unlabeled(mime_type))
    ):
        return signature_type
    return normalized


def base64_head(base64_data: str) -> bytes:
    """The first :data:`CONTENT_HEAD_BYTES` bytes of base64 data, or fewer."""
    try:
        return base64.b64decode(base64_data[: (CONTENT_HEAD_BYTES + 2) // 3 * 4])
    except ValueError:
        return b""


# WebP is checked apart: a RIFF container is also WAV or AVI.
_IMAGE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
    (b"II+\x00", "image/tiff"),  # BigTIFF
    (b"MM\x00+", "image/tiff"),  # BigTIFF
)

_BMP_DIB_HEADER_SIZES = frozenset({12, 40, 52, 56, 64, 108, 124})


def _signature_type(head: bytes) -> str | None:
    if head.startswith(_PDF_SIGNATURE):
        return "application/pdf"
    return _signature_image_type(head)


def has_image_signature(head: bytes) -> bool:
    """True when the first bytes name an image format Pillow decodes."""
    return _signature_image_type(head) is not None


def _signature_image_type(head: bytes) -> str | None:
    for signature, image_type in _IMAGE_SIGNATURES:
        if head.startswith(signature):
            return image_type
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if (
        head.startswith(b"BM")
        and len(head) >= 18
        and int.from_bytes(head[14:18], "little") in _BMP_DIB_HEADER_SIZES
    ):
        return "image/bmp"
    return None


# C0 controls and DEL, except the ones real text holds: TAB, LF, VT, FF, CR and
# ESC (ANSI colour codes in logs). The same rule as the Agents backend sniffer.
_DISALLOWED_CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1a\x1c-\x1f\x7f]")


def is_unlabeled_text(mime_type: str, base64_data: str) -> bool:
    """True when a file sent with no useful type is text by its content.

    A file with an extension the uploader does not know (``.ovpn``) arrives
    with no type, and providers reject ``application/octet-stream``.
    Pass the normalized type, so a known extension keeps its own. Windows-1252
    decodes almost any NUL-free bytes and no label vouches for the content, so
    more than 1% control characters marks the file as not text.
    """
    if not is_unlabeled(mime_type):
        return False
    try:
        text = decode_text(base64_data)
    except ValueError:
        return False
    if not text:
        return False
    limit = len(text) // 100
    for count, _ in enumerate(_DISALLOWED_CONTROLS.finditer(text), 1):
        if count > limit:
            return False
    return True


# Chat model classes that format messages for the Anthropic Messages API, which
# accepts a base64 ``document`` only as ``application/pdf``. Matched by name
# along the MRO so the optional provider packages are never imported here.
_ANTHROPIC_MESSAGES_MODEL_CLASSES = frozenset(
    {
        "langchain_anthropic.chat_models.ChatAnthropic",
        "langchain_google_vertexai.model_garden.ChatAnthropicVertex",
    }
)


def accepts_only_pdf_documents(model: Any) -> bool:
    """True when ``model`` takes base64 documents only as PDF.

    That is Claude reached through the Anthropic Messages API: directly, over
    Bedrock (``ChatAnthropicBedrock`` is a ``ChatAnthropic``), or through Vertex
    AI. Claude over the Bedrock Converse API is not included: Converse reads
    CSV and other document formats natively.
    """
    return any(
        f"{cls.__module__}.{cls.__qualname__}" in _ANTHROPIC_MESSAGES_MODEL_CLASSES
        for cls in type(model).__mro__
    )


# Text formats outside ``text/*`` that a file extension normalizes to.
_TEXT_APPLICATION_MIME_TYPES = frozenset(
    {"application/csv", "application/json", "application/xml"}
)


def is_text(mime_type: str) -> bool:
    """Check if the MIME type represents a text file, such as CSV or JSON."""
    base_type = base_mime_type(mime_type)
    return (
        base_type.startswith("text/")
        or base_type in _TEXT_APPLICATION_MIME_TYPES
        or base_type.endswith(("+json", "+xml"))
    )


# Checked longest first: the UTF-32-LE mark begins with the UTF-16-LE one.
_UNICODE_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def decode_text(base64_data: str) -> str | None:
    """Decode a base64 text file, or return ``None`` when it is not text.

    A UTF-32 or UTF-16 byte-order mark decides the encoding; otherwise UTF-8
    (with or without a BOM) is tried, then Windows-1252, the encoding Excel on
    Windows uses for "CSV" exports. Windows-1252 decodes almost any bytes, so
    a NUL character -- never in text, always in binary and BOM-less UTF-16 --
    marks the file as not text.
    """
    data = base64.b64decode(base64_data)
    encodings = next(
        ((encoding,) for bom, encoding in _UNICODE_BOMS if data.startswith(bom)),
        ("utf-8-sig", "cp1252"),
    )
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        return None if "\x00" in text else text
    return None


_CANONICAL_IMAGE_TYPES: dict[str, str] = {
    alias: fmt.mime_types[0] for fmt in IMAGE_FORMATS for alias in fmt.mime_types
}


def _is_image_type(mime_type: str) -> bool:
    return base_mime_type(mime_type) in _CANONICAL_IMAGE_TYPES


def is_image(mime_type: str) -> bool:
    """Check if the MIME type represents a supported image format."""
    return base_mime_type(mime_type) in IMAGE_MIME_TYPES


def is_tiff(mime_type: str) -> bool:
    """Check if the MIME type represents a TIFF image."""
    return base_mime_type(mime_type) in TIFF_MIME_TYPES


def canonical_image_type(mime_type: str) -> str:
    """The canonical MIME type of an image type alias, as providers accept it."""
    base_type = base_mime_type(mime_type)
    return _CANONICAL_IMAGE_TYPES.get(base_type, base_type)


def is_bmp(mime_type: str) -> bool:
    """Check if the MIME type represents a BMP image."""
    return base_mime_type(mime_type) in BMP_MIME_TYPES


def _format_mb(size_bytes: int, decimals: int = 1) -> str:
    """Format a byte count as MB.

    Args:
        size_bytes: Size in bytes.
        decimals: Number of decimal places (0 for rounded integer).
    """
    return f"{size_bytes / (1024 * 1024):.{decimals}f} MB"


async def _limited_chunks(
    chunks: AsyncIterator[bytes], max_size: int
) -> AsyncIterator[bytes]:
    total = 0
    async for chunk in chunks:
        total += len(chunk)
        if max_size > 0 and total > max_size:
            raise FileTooLargeError(
                f"File exceeds the {_format_mb(max_size, decimals=0)}"
                f" limit for LLM payloads"
                f" (downloaded {_format_mb(total)} so far)"
            )
        yield chunk


async def encode_streamed_base64(
    chunks: AsyncIterator[bytes],
    *,
    max_size: int = 0,
) -> str:
    """Incrementally base64-encode an async stream of byte chunks.

    Encodes chunks as they arrive so the raw file bytes are never assembled
    into a single contiguous buffer. base64 processes 3-byte groups, so a
    remainder of 0-2 bytes is buffered between chunks.

    Args:
        chunks: Async iterator yielding raw byte chunks.
        max_size: Maximum allowed total size in bytes. 0 means unlimited.

    Returns:
        The full base64-encoded string.

    Raises:
        FileTooLargeError: If the total size exceeds max_size.
    """
    encoded_buf = bytearray()
    remainder = b""

    async for chunk in _limited_chunks(chunks, max_size):
        data = remainder + chunk
        usable = len(data) - (len(data) % 3)
        if usable > 0:
            encoded_buf += base64.b64encode(data[:usable])
            remainder = data[usable:]
        else:
            remainder = data

    if remainder:
        encoded_buf += base64.b64encode(remainder)

    result = encoded_buf.decode("ascii")
    del encoded_buf
    return result


_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RETRY_DELAY_SECONDS = 1.0
_RETRYABLE_TRANSPORT_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


def _is_temporary_failure(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUS_CODES
    return isinstance(exc, _RETRYABLE_TRANSPORT_ERRORS)


async def _open_stream(
    stack: AsyncExitStack, url: str, headers: Mapping[str, str] | None
) -> httpx.Response:
    async with AsyncExitStack() as attempt_stack:
        client = await attempt_stack.enter_async_context(
            httpx.AsyncClient(**get_httpx_client_kwargs())
        )
        response = await attempt_stack.enter_async_context(
            client.stream("GET", url, headers=headers)
        )
        response.raise_for_status()
        stack.push_async_exit(attempt_stack.pop_all())
        return response


@asynccontextmanager
async def _stream_download(
    url: str, *, headers: Mapping[str, str] | None = None, max_size: int = 0
):
    """Stream an HTTP download with size enforcement.

    Yields the validated response object. Checks Content-Length upfront
    and raises ValueError if the file is known to exceed the limit. Retries
    once, before yielding, on a temporary transport or HTTP status failure.

    Args:
        url: The URL to download from.
        headers: Headers to send with the request.
        max_size: Maximum allowed file size in bytes. 0 means unlimited.

    Yields:
        The httpx response object, ready for streaming via aiter_bytes().

    Raises:
        FileTooLargeError: If the file exceeds max_size (Content-Length check).
        httpx.HTTPStatusError: If the HTTP request fails.
    """
    async with AsyncExitStack() as stack:
        try:
            response = await _open_stream(stack, url, headers)
        except Exception as exc:
            if not _is_temporary_failure(exc):
                raise
            # Log only the status code or exception class: the URL can carry a
            # SAS token, and str(exc) of an HTTPStatusError embeds the URL.
            reason = (
                f"HTTP {exc.response.status_code}"
                if isinstance(exc, httpx.HTTPStatusError)
                else type(exc).__name__
            )
            logger.warning(
                "Attachment download failed with %s; retrying once in %.0f s",
                reason,
                _RETRY_DELAY_SECONDS,
            )
            await asyncio.sleep(_RETRY_DELAY_SECONDS)
            response = await _open_stream(stack, url, headers)

        if max_size > 0:
            content_length = response.headers.get("content-length")
            if content_length:
                try:
                    content_length_value = int(content_length)
                except ValueError:
                    content_length_value = None
                if content_length_value is not None and content_length_value > max_size:
                    raise FileTooLargeError(
                        f"File is {_format_mb(content_length_value)}"
                        f" which exceeds the {_format_mb(max_size, decimals=0)}"
                        f" limit for Agent LLM payloads"
                    )

        yield response


@asynccontextmanager
async def download_with_head(
    url: str, *, headers: Mapping[str, str] | None = None, max_size: int = 0
) -> AsyncIterator[tuple[bytes, AsyncIterator[bytes]]]:
    """Stream a download once, after peeking at its first bytes.

    Buffers chunks until :data:`CONTENT_HEAD_BYTES` bytes arrived or the stream
    ended. Yields those first bytes (empty for an empty file) and an iterator
    over the whole file, the buffered chunks included. The size limit is
    enforced as chunks arrive, after the Content-Length check of
    :func:`_stream_download`.

    Raises:
        FileTooLargeError: If the file exceeds max_size.
        httpx.HTTPStatusError: If the HTTP request fails.
    """
    async with _stream_download(url, headers=headers, max_size=max_size) as response:
        source = _limited_chunks(response.aiter_bytes(), max_size)
        prefix = bytearray()
        async for chunk in source:
            prefix += chunk
            if len(prefix) >= CONTENT_HEAD_BYTES:
                break

        async def whole_file() -> AsyncIterator[bytes]:
            if prefix:
                yield bytes(prefix)
            async for chunk in source:
                yield chunk

        yield bytes(prefix[:CONTENT_HEAD_BYTES]), whole_file()


async def buffer_stream(chunks: AsyncIterator[bytes]) -> io.BytesIO:
    """Collect an async stream of byte chunks into a buffer, rewound for reading."""
    buf = io.BytesIO()
    async for chunk in chunks:
        buf.write(chunk)
    buf.seek(0)
    return buf


async def stream_tiff_to_content_blocks(
    url: str, *, headers: Mapping[str, str] | None = None, max_size: int = 0
) -> list[DataContentBlock]:
    """Download a TIFF or BMP via streaming and convert each page to a content block.

    Streams the HTTP response directly into a buffer for PIL, enforcing
    size limits as chunks arrive. Each TIFF page or BMP image is converted to PNG,
    base64-encoded, and wrapped in a DataContentBlock immediately so
    the raw PNG bytes can be freed.

    Args:
        url: The URL to download from.
        headers: Headers to send with the request.
        max_size: Maximum allowed file size in bytes. 0 means unlimited.

    Returns:
        A list of DataContentBlock instances, one per page. An empty
        file has no pages.

    Raises:
        FileTooLargeError: If the file exceeds max_size.
        httpx.HTTPStatusError: If the HTTP request fails.
    """
    async with download_with_head(url, headers=headers, max_size=max_size) as (
        head,
        chunks,
    ):
        if not head:
            return []
        buf = await buffer_stream(chunks)
    return tiff_to_content_blocks(buf)


def tiff_to_content_blocks(buf: io.BytesIO) -> list[DataContentBlock]:
    """Convert each page of the TIFF or BMP in ``buf`` to a PNG image block."""
    from langchain_core.messages.content import create_image_block
    from PIL import Image, ImageSequence

    blocks: list[DataContentBlock] = []
    with Image.open(buf) as img:
        for frame in ImageSequence.Iterator(img):
            png_buf = io.BytesIO()
            frame.convert("RGBA").save(png_buf, format="PNG")
            png_b64 = base64.b64encode(png_buf.getvalue()).decode("ascii")
            blocks.append(create_image_block(base64=png_b64, mime_type="image/png"))
    return blocks


async def download_file_base64(
    url: str, *, headers: Mapping[str, str] | None = None, max_size: int = 0
) -> str:
    """Download a file from a URL and return its content as a base64 string.

    Args:
        url: The URL to download from.
        headers: Headers to send with the request.
        max_size: Maximum allowed file size in bytes. 0 means unlimited.

    Raises:
        FileTooLargeError: If the file exceeds max_size.
        httpx.HTTPStatusError: If the HTTP request fails.
    """
    async with _stream_download(url, headers=headers, max_size=max_size) as response:
        return await encode_streamed_base64(response.aiter_bytes(), max_size=max_size)
