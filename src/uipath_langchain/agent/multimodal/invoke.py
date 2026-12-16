"""LLM invocation with multimodal file attachments."""

import base64
import io
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    DataContentBlock,
    HumanMessage,
)
from langchain_core.messages.content import create_file_block, create_image_block
from uipath.runtime.errors import UiPathErrorCategory

from uipath_langchain._utils._attachments import (
    ATTACHMENT_ID_EXTRA,
    ATTACHMENT_MIME_TYPE_EXTRA,
    ATTACHMENT_NAME_EXTRA,
)

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode
from .types import MAX_FILE_SIZE_BYTES, FileInfo
from .utils import (
    FileTooLargeError,
    base64_head,
    canonical_image_type,
    content_mime_type,
    decode_text,
    download_file_base64,
    is_bmp,
    is_image,
    is_pdf,
    is_text,
    is_tiff,
    is_unlabeled_text,
    normalize_mime_type,
    sanitize_filename,
    stream_tiff_to_content_blocks,
    tiff_to_content_blocks,
)

logger = logging.getLogger("uipath")

_GONE_STATUSES = frozenset({404, 410})


def file_part_filename(name: str, mime_type: str) -> str | None:
    """Return the ``filename`` a file sent as ``mime_type`` carries.

    ``mime_type`` is the type the file is sent as, :attr:`FileInfo.sent_mime_type`,
    which
    :func:`build_file_content_blocks_for` sets. Images, TIFF pages and BMP images
    go out as image blocks, which carry no filename, so they return ``None``.
    """
    if _is_converted_image(mime_type) or is_image(mime_type):
        return None
    return sanitize_filename(name)


def _is_converted_image(mime_type: str) -> bool:
    return is_tiff(mime_type) or is_bmp(mime_type)


def _file_error(
    title: str,
    detail: str,
    category: UiPathErrorCategory = UiPathErrorCategory.USER,
    status: int | None = None,
) -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.FILE_ERROR,
        title=title,
        detail=detail,
        category=category,
        status=status,
    )


def _empty_file_error(file_info: FileInfo) -> AgentRuntimeError:
    return _file_error(
        "Attachment is empty", f"File '{file_info.name}' has no content."
    )


@contextmanager
def _download_errors(file_info: FileInfo) -> Iterator[None]:
    try:
        yield
    except FileTooLargeError as exc:
        raise _file_error(
            "File attachment too large", f"File '{file_info.name}': {exc}"
        ) from exc
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        phrase = (
            f" ({exc.response.reason_phrase})" if exc.response.reason_phrase else ""
        )
        raise _file_error(
            "Attachment could not be downloaded",
            f"Downloading '{file_info.name}' from storage failed with HTTP "
            f"{status}{phrase}.",
            category=(
                UiPathErrorCategory.USER
                if status in _GONE_STATUSES
                else UiPathErrorCategory.SYSTEM
            ),
            status=status,
        ) from exc
    except httpx.RequestError as exc:
        raise _file_error(
            "Attachment could not be downloaded",
            f"Downloading '{file_info.name}' from storage failed: "
            f"{type(exc).__name__}.",
            category=UiPathErrorCategory.SYSTEM,
        ) from exc


@contextmanager
def _image_conversion_errors(file_info: FileInfo, mime_type: str) -> Iterator[None]:
    try:
        yield
    except (httpx.HTTPError, FileTooLargeError):
        raise
    except Exception as exc:
        raise _file_error(
            "Attachment could not be read",
            f"File '{file_info.name}' is not a valid "
            f"{'BMP' if is_bmp(mime_type) else 'TIFF'} image.",
        ) from exc


def _tagged_pages(
    file_info: FileInfo, pages: list[DataContentBlock], mime_type: str
) -> list[DataContentBlock]:
    if file_info.attachment_id:
        for page in pages:
            cast(dict[str, Any], page).setdefault("extras", {}).update(
                {
                    ATTACHMENT_ID_EXTRA: str(file_info.attachment_id),
                    ATTACHMENT_NAME_EXTRA: file_info.name,
                    ATTACHMENT_MIME_TYPE_EXTRA: "image/bmp"
                    if is_bmp(mime_type)
                    else "image/tiff",
                }
            )
    return pages


async def _converted_image_content_blocks(
    file_info: FileInfo, max_size: int, mime_type: str
) -> list[DataContentBlock]:
    with _download_errors(file_info), _image_conversion_errors(file_info, mime_type):
        pages = await stream_tiff_to_content_blocks(
            file_info.url, headers=file_info.headers, max_size=max_size
        )
    if not pages:
        raise _empty_file_error(file_info)
    return _tagged_pages(file_info, pages, mime_type)


def _downloaded_converted_image_content_blocks(
    file_info: FileInfo, base64_file: str, mime_type: str
) -> list[DataContentBlock]:
    with _image_conversion_errors(file_info, mime_type):
        pages = tiff_to_content_blocks(io.BytesIO(base64.b64decode(base64_file)))
    return _tagged_pages(file_info, pages, mime_type)


async def build_file_content_blocks_for(
    file_info: FileInfo,
    *,
    max_size: int = MAX_FILE_SIZE_BYTES,
    pdf_only_documents: bool = False,
    content_typing: bool = True,
) -> list[DataContentBlock]:
    """Build LangChain content blocks for a single file attachment.

    Sets ``file_info.sent_mime_type`` to the type the file is sent as.

    The file is sent with the type :func:`content_mime_type` gives it: the
    declared MIME type reconciled with the filename extension, so a ``.csv``
    labeled ``application/vnd.ms-excel`` by a Windows uploader is sent as
    ``text/csv`` instead of being parsed by the provider as a corrupt binary
    workbook, and for a file declared with no useful type, the PDF or image
    type its bytes name. An image declared as another image type is sent as
    the image type its bytes name. One whose type is still unknown
    (``client.ovpn``) is sent as ``text/plain`` if its bytes are text.
    Images then become image blocks, TIFFs are split into per-page PNG blocks
    and BMPs are converted to PNG blocks (a file whose type after extension
    normalization is TIFF or BMP is streamed; one found only by its bytes is
    converted from the downloaded copy; a BMP is never found by its extension),
    and every other MIME type — PDF, text, office documents, and any
    arbitrary binary — is wrapped in a generic file block. Provider
    compatibility for non-image formats is delegated to the LLM, except with
    ``pdf_only_documents``: then a text file, such as a CSV, is sent as a
    text document, since the model rejects any base64 document but a PDF.
    An image or file block built from a job attachment carries the
    attachment's id and name in ``extras``, so a guardrail can forward a
    reference to it. A text document carries none: Claude clients send it to
    the provider as is, and the provider rejects unknown fields.

    Args:
        file_info: File URL, name, and MIME type.
        max_size: Maximum allowed raw file size in bytes. LLM providers
            enforce payload limits; base64 encoding adds ~30% overhead.
        pdf_only_documents: The model accepts base64 documents only as PDF,
            as Claude does (see :func:`accepts_only_pdf_documents`).
        content_typing: Read an image, TIFF or BMP signature from a file declared
            with no useful type or as another image type. Without it the file is
            typed from its declared type and name, plus the PDF and text checks,
            as PII masking expects (see
            :func:`~uipath_langchain.agent.tools.internal_tools.analyze_files_tool.add_files_to_message`).

    Returns:
        A list of DataContentBlock instances for the file.

    Raises:
        AgentRuntimeError: A ``FILE_ERROR`` if the file exceeds the size limit
            for LLM payloads, is empty, is a TIFF or BMP that cannot be decoded, or
            cannot be downloaded.
    """
    blocks, file_info.sent_mime_type = await _build_file_content_blocks(
        file_info,
        max_size=max_size,
        pdf_only_documents=pdf_only_documents,
        content_typing=content_typing,
    )
    return blocks


async def _build_file_content_blocks(
    file_info: FileInfo,
    *,
    max_size: int,
    pdf_only_documents: bool,
    content_typing: bool,
) -> tuple[list[DataContentBlock], str]:
    mime_type = normalize_mime_type(file_info.mime_type, file_info.name)
    if mime_type != file_info.mime_type:
        logger.info(
            "Attachment '%s' was declared as %r; sending it as %r based on its "
            "file extension",
            file_info.name,
            file_info.mime_type,
            mime_type,
        )

    if _is_converted_image(mime_type):
        blocks = await _converted_image_content_blocks(file_info, max_size, mime_type)
        return blocks, mime_type

    with _download_errors(file_info):
        base64_file = await download_file_base64(
            file_info.url, headers=file_info.headers, max_size=max_size
        )

    if not base64_file:
        raise _empty_file_error(file_info)

    tags = _attachment_tags(file_info)
    mime_type = _content_type(file_info, mime_type, base64_file, content_typing)

    if _is_converted_image(mime_type):
        blocks = _downloaded_converted_image_content_blocks(
            file_info, base64_file, mime_type
        )
        return blocks, mime_type

    if is_image(mime_type):
        image_type = canonical_image_type(mime_type)
        image = create_image_block(base64=base64_file, mime_type=image_type, **tags)
        return [image], image_type

    if is_pdf(mime_type):
        # Providers match the media type exactly: parameters such as
        # ``; name="inv.pdf"`` make Anthropic reject the document.
        mime_type = "application/pdf"
    elif pdf_only_documents and is_text(mime_type):
        text = decode_text(base64_file)
        if text is not None:
            # Anthropic-native: LangChain's ``text-plain`` block is not converted
            # by every Claude client (Vertex passes it through as is).
            document = {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": text},
                "title": file_info.name or "document",
            }
            return [cast(DataContentBlock, document)], mime_type

    mime_type = mime_type or "application/octet-stream"
    block = create_file_block(
        base64=base64_file,
        mime_type=mime_type,
        filename=file_part_filename(file_info.name, mime_type),
        **tags,
    )
    return [block], mime_type


def _attachment_tags(file_info: FileInfo) -> dict[str, str]:
    if not file_info.attachment_id:
        return {}
    return {
        ATTACHMENT_ID_EXTRA: str(file_info.attachment_id),
        ATTACHMENT_NAME_EXTRA: file_info.name,
    }


def _content_type(
    file_info: FileInfo, mime_type: str, base64_file: str, content_typing: bool
) -> str:
    """The type a downloaded file is sent as, given ``mime_type`` from its label."""
    content_type = content_mime_type(
        file_info.mime_type,
        file_info.name,
        base64_head(base64_file),
        images=content_typing,
        relabel_images=content_typing,
    )
    if content_type == mime_type and is_unlabeled_text(mime_type, base64_file):
        content_type = "text/plain"
    if content_type != mime_type:
        logger.info(
            "Attachment '%s' was declared as %r; sending it as %r based on its content",
            file_info.name,
            file_info.mime_type,
            content_type,
        )
    return content_type


async def build_file_content_blocks(files: list[FileInfo]) -> list[DataContentBlock]:
    """Build content blocks from file attachments.

    Files are processed sequentially to avoid loading multiple large files
    into memory simultaneously.

    Args:
        files: List of file information to convert to content blocks

    Returns:
        List of DataContentBlock instances for the files
    """
    if not files:
        return []

    file_content_blocks: list[DataContentBlock] = []
    for file in files:
        blocks = await build_file_content_blocks_for(file)
        file_content_blocks.extend(blocks)
    return file_content_blocks


async def llm_call_with_files(
    messages: list[AnyMessage],
    files: list[FileInfo],
    model: BaseChatModel,
) -> AIMessage:
    """Invoke an LLM with file attachments.

    Downloads files, creates content blocks, and appends them as a HumanMessage.
    If no files are provided, equivalent to model.ainvoke().

    Args:
        messages: The conversation messages to send to the LLM.
        files: List of file attachments to include.
        model: The LLM model to invoke.

    Returns:
        The AIMessage response from the LLM.

    Raises:
        TypeError: If the LLM returns something other than AIMessage.
    """
    if not files:
        response = await model.ainvoke(messages)
        if not isinstance(response, AIMessage):
            raise TypeError(
                f"LLM returned {type(response).__name__} instead of AIMessage"
            )
        return response

    content_blocks: list[Any] = []
    for file_info in files:
        blocks = await build_file_content_blocks_for(file_info)
        content_blocks.extend(blocks)

    file_message = HumanMessage(content_blocks=content_blocks)
    all_messages = list(messages) + [file_message]

    response = await model.ainvoke(all_messages)

    del all_messages, file_message, content_blocks

    if not isinstance(response, AIMessage):
        raise TypeError(f"LLM returned {type(response).__name__} instead of AIMessage")
    return response
