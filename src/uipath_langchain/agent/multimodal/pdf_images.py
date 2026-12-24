import asyncio
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal, cast

from langchain_core.messages import ContentBlock
from langchain_core.messages.content import create_image_block
from uipath.runtime.errors import UiPathErrorCategory

from ..exceptions import AgentRuntimeError, AgentRuntimeErrorCode

logger = logging.getLogger("uipath")

PdfRenderingMode = Literal["pages", "strips"]

_RENDER_WORKER = Path(__file__).with_name("_pdf_render_worker.py")
# Keep in sync with _LIMIT_EXIT_STATUS in the worker, which is never imported here.
_LIMIT_EXIT_STATUS = 3
# The interpreter's statuses for an uncaught exception, such as a failed import, and for
# a worker script it cannot open. Neither says anything about the PDF.
_PYTHON_EXIT_STATUSES = (1, 2)
_MAX_LOGGED_STDERR_BYTES = 2000
_RENDER_SLOT = BoundedSemaphore(1)


@dataclass
class PdfRenderBudget:
    images: int = 20
    pixels: int = 100_000_000
    source_bytes: int = 30 * 1024 * 1024
    jpeg_bytes: int = 20 * 1024 * 1024
    seconds: float = 30
    # Waiting for other renders is limited separately: it says nothing about the PDFs.
    wait_seconds: float = 30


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
    source_size = len(data) // 4 * 3 - data.endswith("=") - data.endswith("==")
    if source_size > budget.source_bytes:
        raise _limit_error(name, "The PDF inputs exceed 30 MiB in total.")

    loop = asyncio.get_running_loop()
    await _acquire_render_slot(budget)
    started = loop.time()
    try:
        async with asyncio.timeout(budget.seconds):
            status, output, stderr = await _render_in_subprocess(data, mode, budget)
    except TimeoutError as exc:
        raise _limit_error(name, "PDF rendering timed out.") from exc
    except OSError as exc:
        raise _start_error(name) from exc
    finally:
        _RENDER_SLOT.release()
        budget.seconds -= loop.time() - started

    if status == _LIMIT_EXIT_STATUS:
        raise _limit_error(name, output.decode().strip())
    if status != 0:
        logger.warning(
            "PDF render worker exited with status %s: %s",
            status,
            stderr[-_MAX_LOGGED_STDERR_BYTES:].decode(errors="replace").strip(),
        )
    if status in _PYTHON_EXIT_STATUSES:
        raise _start_error(name)
    if status != 0:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.FILE_ERROR,
            title="PDF could not be rendered",
            detail=f"File '{name}': provide a valid, unlocked PDF.",
            category=UiPathErrorCategory.USER,
        )

    budget.source_bytes -= source_size
    budget.images, budget.pixels, budget.jpeg_bytes, images = json.loads(output)
    blocks: list[ContentBlock] = []
    for label, image_data in images:
        blocks.append({"type": "text", "text": f"{name}, {label}"})
        if original_detail:
            blocks.append(
                cast(
                    ContentBlock,
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_data}",
                            "detail": "original",
                        },
                        "extras": tags,
                    },
                )
            )
        else:
            blocks.append(
                create_image_block(base64=image_data, mime_type="image/jpeg", **tags)
            )
    return blocks


async def _acquire_render_slot(budget: PdfRenderBudget) -> None:
    """Wait for the process-wide render slot, which the caller must then release."""
    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        async with asyncio.timeout(budget.wait_seconds):
            while not _RENDER_SLOT.acquire(blocking=False):
                await asyncio.sleep(0.05)
    except TimeoutError as exc:
        raise AgentRuntimeError(
            code=AgentRuntimeErrorCode.FILE_ERROR,
            title="PDF rendering is busy",
            detail="Try Analyze Files again in a moment.",
            category=UiPathErrorCategory.SYSTEM,
        ) from exc
    finally:
        budget.wait_seconds -= loop.time() - started


def _start_error(name: str) -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.FILE_ERROR,
        title="PDF renderer could not start",
        detail=f"Try Analyze Files again for file '{name}'.",
        category=UiPathErrorCategory.SYSTEM,
    )


def _limit_error(name: str, message: str) -> AgentRuntimeError:
    return AgentRuntimeError(
        code=AgentRuntimeErrorCode.FILE_ERROR,
        title="PDF rendering limit exceeded",
        detail=f"File '{name}': {message} Select native PDF or split the PDFs.",
        category=UiPathErrorCategory.USER,
    )


async def _render_in_subprocess(
    data: str, mode: PdfRenderingMode, budget: PdfRenderBudget
) -> tuple[int, bytes, bytes]:
    spawn = asyncio.create_task(
        asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            str(_RENDER_WORKER),
            mode,
            str(budget.images),
            str(budget.pixels),
            str(budget.jpeg_bytes),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    )
    try:
        process = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        process = await spawn
        _kill(process)
        await process.communicate()
        raise

    communication = asyncio.create_task(process.communicate(data.encode("ascii")))
    try:
        output, stderr = await asyncio.shield(communication)
    except asyncio.CancelledError:
        _kill(process)
        await communication
        raise
    assert process.returncode is not None
    return process.returncode, output, stderr


def _kill(process: asyncio.subprocess.Process) -> None:
    try:
        process.kill()
    except ProcessLookupError:
        pass
