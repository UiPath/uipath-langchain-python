"""Utility functions for multimodal file handling."""

import base64
import codecs
import io
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

import httpx
from langchain_core.messages import DataContentBlock
from uipath._utils._ssl_context import get_httpx_client_kwargs

from .types import (
    IMAGE_MIME_TYPES,
    MANY_IMAGES_MAX_SIDE_PX,
    MANY_IMAGES_THRESHOLD,
    MAX_IMAGE_SIDE_PX,
    TIFF_MIME_TYPES,
)

logger = logging.getLogger("uipath")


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
    "png": ("image/png",),
    "jpg": ("image/jpeg", "image/jpg"),
    "jpeg": ("image/jpeg", "image/jpg"),
    "gif": ("image/gif",),
    "webp": ("image/webp",),
    "tif": ("image/tiff", "image/x-tiff"),
    "tiff": ("image/tiff", "image/x-tiff"),
}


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
    """Return the MIME type to send to the provider for ``filename``.

    The declared type comes from whoever uploaded the attachment and is not
    always right: Windows clients label ``.csv`` as ``application/vnd.ms-excel``
    (the registry mapping when Excel is installed), others send
    ``application/octet-stream`` for everything, and some send nothing at all.
    Providers trust the MIME type — OpenAI reads it from the data URL and
    Bedrock maps it to the document ``format`` — so a mislabeled CSV is parsed
    as a legacy binary workbook and rejected as corrupted. The sanitized
    filename cannot compensate because it no longer carries an extension.

    When the filename has a known extension and the declared type is missing,
    generic, or does not match that extension, the extension wins. An unknown
    extension, or a declared type that already matches (parameters such as
    ``; charset=utf-8`` are ignored for the comparison), leaves the declared
    value untouched, so correctly labeled attachments are sent exactly as before.
    """
    declared = (mime_type or "").strip()
    accepted = _EXTENSION_MIME_TYPES.get(_file_extension(filename))
    if not accepted:
        return declared
    if base_mime_type(declared) in accepted:
        return declared
    return accepted[0]


def is_pdf(mime_type: str) -> bool:
    """Check if the MIME type represents a PDF document."""
    return base_mime_type(mime_type) == "application/pdf"


_PDF_SIGNATURE = b"%PDF-"


# Enough leading bytes for every signature below.
CONTENT_HEAD_BYTES = 16


def is_unlabeled(mime_type: str) -> bool:
    """True when the declared type says nothing about the content."""
    return base_mime_type(mime_type) in _UNLABELED_MIME_TYPES


def content_mime_type(
    mime_type: str, filename: str, head: bytes, *, images: bool = True
) -> str:
    """The type a file really is, from its declared type, its name and its first bytes.

    The answer for every tool that sends an attachment to a model. The extension
    repairs a wrong or missing declared type (:func:`normalize_mime_type`).
    A file declared with no useful type whose bytes are a PDF is a PDF whatever its
    extension, as connectors keep the source file's name; one whose extension is
    unknown too has the image type its signature names. ``head`` is the first
    :data:`CONTENT_HEAD_BYTES` bytes, or the whole file; an empty head leaves the
    normalized type. Text is not decided here: it needs the whole file
    (:func:`is_unlabeled_text`). Without ``images`` image and TIFF signatures are
    not read, so only the PDF check can change the type.
    """
    if is_unlabeled(mime_type) and head.startswith(_PDF_SIGNATURE):
        return "application/pdf"
    normalized = normalize_mime_type(mime_type, filename)
    if (
        images
        and is_unlabeled(normalized)
        and (image_type := _signature_image_type(head))
    ):
        return image_type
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
)


def _signature_image_type(head: bytes) -> str | None:
    for signature, image_type in _IMAGE_SIGNATURES:
        if head.startswith(signature):
            return image_type
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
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


def is_image(mime_type: str) -> bool:
    """Check if the MIME type represents a supported image format."""
    return base_mime_type(mime_type) in IMAGE_MIME_TYPES


def is_tiff(mime_type: str) -> bool:
    """Check if the MIME type represents a TIFF image."""
    return base_mime_type(mime_type) in TIFF_MIME_TYPES


def _format_mb(size_bytes: int, decimals: int = 1) -> str:
    """Format a byte count as MB.

    Args:
        size_bytes: Size in bytes.
        decimals: Number of decimal places (0 for rounded integer).
    """
    return f"{size_bytes / (1024 * 1024):.{decimals}f} MB"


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
    total = 0

    async for chunk in chunks:
        total += len(chunk)
        if max_size > 0 and total > max_size:
            raise FileTooLargeError(
                f"File exceeds the {_format_mb(max_size, decimals=0)}"
                f" limit for LLM payloads"
                f" (downloaded {_format_mb(total)} so far)"
            )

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


@asynccontextmanager
async def _stream_download(url: str, *, max_size: int = 0):
    """Stream an HTTP download with size enforcement.

    Yields the validated response object. Checks Content-Length upfront
    and raises ValueError if the file is known to exceed the limit.

    Args:
        url: The URL to download from.
        max_size: Maximum allowed file size in bytes. 0 means unlimited.

    Yields:
        The httpx response object, ready for streaming via aiter_bytes().

    Raises:
        FileTooLargeError: If the file exceeds max_size (Content-Length check).
        httpx.HTTPStatusError: If the HTTP request fails.
    """
    async with httpx.AsyncClient(**get_httpx_client_kwargs()) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()

            if max_size > 0:
                content_length = response.headers.get("content-length")
                if content_length:
                    try:
                        content_length_value = int(content_length)
                    except ValueError:
                        content_length_value = None
                    if (
                        content_length_value is not None
                        and content_length_value > max_size
                    ):
                        raise FileTooLargeError(
                            f"File is {_format_mb(content_length_value)}"
                            f" which exceeds the {_format_mb(max_size, decimals=0)}"
                            f" limit for Agent LLM payloads"
                        )

            yield response


async def stream_tiff_to_content_blocks(
    url: str, *, max_size: int = 0
) -> list[DataContentBlock]:
    """Download a TIFF via streaming and convert each page to a content block.

    Streams the HTTP response directly into a buffer for PIL, enforcing
    size limits as chunks arrive. Each TIFF page is converted to PNG,
    base64-encoded, and wrapped in a DataContentBlock immediately so
    the raw PNG bytes can be freed.

    Args:
        url: The URL to download from.
        max_size: Maximum allowed file size in bytes. 0 means unlimited.

    Returns:
        A list of DataContentBlock instances, one per TIFF page. An empty
        file has no pages.

    Raises:
        FileTooLargeError: If the file exceeds max_size.
        httpx.HTTPStatusError: If the HTTP request fails.
    """
    async with _stream_download(url, max_size=max_size) as response:
        buf = io.BytesIO()
        total = 0
        async for chunk in response.aiter_bytes():
            total += len(chunk)
            if max_size > 0 and total > max_size:
                raise FileTooLargeError(
                    f"File exceeds the {_format_mb(max_size, decimals=0)}"
                    f" limit for LLM payloads"
                    f" (downloaded {_format_mb(total)} so far)"
                )
            buf.write(chunk)

    if total == 0:
        return []

    buf.seek(0)
    return tiff_to_content_blocks(buf)


def tiff_to_content_blocks(buf: io.BytesIO) -> list[DataContentBlock]:
    """Convert each page of the TIFF in ``buf`` to a PNG image content block."""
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


def max_image_side(image_count: int) -> int:
    """The longest side, in pixels, the model accepts for any image of a request.

    Args:
        image_count: How many images the request holds.
    """
    if image_count > MANY_IMAGES_THRESHOLD:
        return MANY_IMAGES_MAX_SIDE_PX
    return MAX_IMAGE_SIDE_PX


# The Pillow format a downscaled image is saved in, by the type its block declares.
_PIL_FORMATS = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/gif": "GIF",
    "image/webp": "WEBP",
}
_LOSSY_QUALITY = 90


def downscale_image_base64(data: str, mime_type: str, max_side: int) -> str | None:
    """Shrink a base64 image so neither side is longer than ``max_side`` pixels.

    The aspect ratio is kept, and the EXIF orientation is applied first, since the
    re-encoded image carries no EXIF. The image is saved in the format
    ``mime_type`` names, so the block's type stays true.

    Returns:
        The downscaled image as base64, or ``None`` when the image already fits
        or cannot be read; the provider then judges the original.
    """
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(base64.b64decode(data))) as img:
            if max(img.size) <= max_side:
                return None
            original_size = img.size
            image_format = _PIL_FORMATS.get(base_mime_type(mime_type)) or img.format
            resized = ImageOps.exif_transpose(img)
            resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            if image_format == "JPEG" and resized.mode not in ("RGB", "L", "CMYK"):
                resized = resized.convert("RGB")
            out = io.BytesIO()
            save_options = (
                {"quality": _LOSSY_QUALITY} if image_format in ("JPEG", "WEBP") else {}
            )
            resized.save(out, format=image_format, **save_options)
    except Exception as exc:
        logger.warning(
            "Could not downscale an image to %d px: %s: %s",
            max_side,
            type(exc).__name__,
            exc,
        )
        return None
    logger.info(
        "Downscaled an image from %dx%d to %dx%d px, the model's limit for this "
        "request",
        *original_size,
        *resized.size,
    )
    return base64.b64encode(out.getvalue()).decode("ascii")


def fit_images_to_request(blocks: list[DataContentBlock]) -> None:
    """Downscale, in place, the image blocks one request sends to the model.

    Claude rejects the whole request when one image is wider or taller than
    :func:`max_image_side` allows for the number of images in it, so every image
    block over that limit is shrunk to it. Smaller images are left untouched.
    Other providers scale images down to well under these limits themselves, so
    the limits apply whatever the model.

    Args:
        blocks: The request's content blocks; every image among them counts.
    """
    images = [
        block
        for block in blocks
        if block.get("type") == "image" and isinstance(block.get("base64"), str)
    ]
    max_side = max_image_side(len(images))
    for block in images:
        image = cast(dict[str, Any], block)
        resized = downscale_image_base64(
            image["base64"], image.get("mime_type") or "", max_side
        )
        if resized is not None:
            image["base64"] = resized


async def download_file_base64(url: str, *, max_size: int = 0) -> str:
    """Download a file from a URL and return its content as a base64 string.

    Args:
        url: The URL to download from.
        max_size: Maximum allowed file size in bytes. 0 means unlimited.

    Raises:
        FileTooLargeError: If the file exceeds max_size.
        httpx.HTTPStatusError: If the HTTP request fails.
    """
    async with _stream_download(url, max_size=max_size) as response:
        return await encode_streamed_base64(response.aiter_bytes(), max_size=max_size)
