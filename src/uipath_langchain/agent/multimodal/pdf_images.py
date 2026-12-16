import asyncio
import base64
import io
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from threading import BoundedSemaphore
from typing import Literal, cast

from langchain_core.messages import ContentBlock
from langchain_core.messages.content import create_image_block
from PIL import Image
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode

PdfRenderingMode = Literal["pages", "strips"]

_DPI_SCALE = 150 / 72
_OVERVIEW_SIDE = 1200
_STRIPS = 4
_STRIP_OVERLAP = 0.15
_MAX_IMAGES = 20
_MAX_PAGE_SIDE = 6000
_MAX_PAGE_PIXELS = 20_000_000
_MAX_RENDERED_PIXELS = 100_000_000
_MAX_SOURCE_BYTES = 30 * 1024 * 1024
_MAX_JPEG_BYTES = 20 * 1024 * 1024
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-render")
_PENDING_RENDERS = BoundedSemaphore(4)


@dataclass
class PdfRenderBudget:
    images: int = _MAX_IMAGES
    pixels: int = _MAX_RENDERED_PIXELS
    source_bytes: int = _MAX_SOURCE_BYTES
    jpeg_bytes: int = _MAX_JPEG_BYTES


class _RenderLimitError(ValueError):
    pass


async def render_pdf_images(
    data: str,
    name: str,
    mode: PdfRenderingMode,
    budget: PdfRenderBudget,
    *,
    tags: dict[str, str],
    original_detail: bool,
) -> list[ContentBlock]:
    """Render a downloaded PDF with the remaining budget for the analysis call."""
    if not _PENDING_RENDERS.acquire(blocking=False):
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.FILE_ERROR,
            title="PDF rendering is busy",
            detail="Try Analyze Files again in a moment.",
            category=UiPathErrorCategory.SYSTEM,
        )

    try:
        job = _EXECUTOR.submit(_render, data, name, mode, budget, tags, original_detail)
    except BaseException:
        _PENDING_RENDERS.release()
        raise
    job.add_done_callback(lambda _: _PENDING_RENDERS.release())
    return await asyncio.wrap_future(job)


def _render(
    data: str,
    name: str,
    mode: PdfRenderingMode,
    budget: PdfRenderBudget,
    tags: dict[str, str],
    original_detail: bool,
) -> list[ContentBlock]:
    from pypdfium2 import PdfDocument, PdfiumError  # type: ignore[import-untyped]

    try:
        source_size = len(data) // 4 * 3 - data.endswith("=") - data.endswith("==")
        budget.source_bytes -= source_size
        if budget.source_bytes < 0:
            raise _RenderLimitError("The PDF inputs exceed 30 MiB in total.")

        with PdfDocument(base64.b64decode(data)) as document:
            document.init_forms()
            page_count = len(document)
            if not page_count:
                raise ValueError("Empty PDF")
            budget.images -= page_count * (1 if mode == "pages" else 1 + _STRIPS)
            if budget.images < 0:
                raise _RenderLimitError(
                    f"The PDFs would produce more than {_MAX_IMAGES} images in total."
                )
            blocks: list[ContentBlock] = []
            for index in range(page_count):
                with closing(document[index]) as page:
                    width, height = (
                        math.ceil(side * _DPI_SCALE) for side in page.get_size()
                    )
                    _check_pixels(width, height, budget)
                    with (
                        closing(
                            page.render(scale=_DPI_SCALE, limit_image_cache=True)
                        ) as bitmap,
                        bitmap.to_pil() as image,
                    ):
                        _add_page(
                            blocks,
                            image,
                            mode,
                            f"{name}, page {index + 1}",
                            budget,
                            tags,
                            original_detail,
                        )
            return blocks
    except _RenderLimitError as exc:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.FILE_ERROR,
            title="PDF rendering limit exceeded",
            detail=f"File '{name}': {exc} Select native PDF or split the PDFs.",
            category=UiPathErrorCategory.USER,
        ) from exc
    except (PdfiumError, ValueError, OSError, OverflowError) as exc:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.FILE_ERROR,
            title="PDF could not be rendered",
            detail=f"File '{name}': provide a valid, unlocked PDF.",
            category=UiPathErrorCategory.USER,
        ) from exc


def _check_pixels(width: int, height: int, budget: PdfRenderBudget) -> None:
    if (
        min(width, height) <= 0
        or max(width, height) > _MAX_PAGE_SIDE
        or width * height > _MAX_PAGE_PIXELS
    ):
        raise _RenderLimitError("A page exceeds the supported image dimensions.")
    budget.pixels -= width * height
    if budget.pixels < 0:
        raise _RenderLimitError("The PDF pages exceed the total pixel limit.")


def _add_page(
    blocks: list[ContentBlock],
    page: Image.Image,
    mode: PdfRenderingMode,
    label: str,
    budget: PdfRenderBudget,
    tags: dict[str, str],
    original_detail: bool,
) -> None:
    if mode == "pages":
        _add_image(blocks, page, label, budget, tags, original_detail)
        return

    with page.copy() as overview:
        overview.thumbnail((_OVERVIEW_SIDE, _OVERVIEW_SIDE))
        _add_image(blocks, overview, f"{label} overview", budget, tags, original_detail)

    strip_width = math.ceil(page.width / (_STRIPS - _STRIP_OVERLAP * (_STRIPS - 1)))
    for index in range(_STRIPS):
        left = round(index * (page.width - strip_width) / (_STRIPS - 1))
        with page.crop((left, 0, left + strip_width, page.height)) as strip:
            _add_image(
                blocks,
                strip,
                f"{label}, overlapping strip {index + 1} of {_STRIPS} from left to right",
                budget,
                tags,
                original_detail,
            )


def _add_image(
    blocks: list[ContentBlock],
    image: Image.Image,
    label: str,
    budget: PdfRenderBudget,
    tags: dict[str, str],
    original_detail: bool,
) -> None:
    with io.BytesIO() as output:
        image.save(output, "JPEG", quality=90)
        budget.jpeg_bytes -= output.tell()
        if budget.jpeg_bytes < 0:
            raise _RenderLimitError("The rendered images exceed 20 MiB in total.")
        data = base64.b64encode(output.getbuffer()).decode()

    blocks.append({"type": "text", "text": label})
    if original_detail:
        blocks.append(
            cast(
                ContentBlock,
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{data}",
                        "detail": "original",
                    },
                    "extras": tags,
                },
            )
        )
    else:
        blocks.append(create_image_block(base64=data, mime_type="image/jpeg", **tags))
