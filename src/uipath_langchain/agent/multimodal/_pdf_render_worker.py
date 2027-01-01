import base64
import io
import json
import math
import sys
from contextlib import closing

from pypdfium2 import PdfDocument, PdfiumError, PdfPage

_DPI_SCALE = 150 / 72
_OVERVIEW_SIDE = 1200
_STRIPS = 4
_STRIP_OVERLAP = 0.15
_MAX_PAGE_SIDE = 12000
_MAX_PAGE_PIXELS = 80_000_000
_MAX_IMAGE_PIXELS = 36_000_000
_MAX_MEMORY_BYTES = 3 * 1024**3
# Not 1 or 2: the interpreter exits with 1 on an uncaught exception and with 2 when it
# cannot open the script.
_LIMIT_EXIT_STATUS = 3
_BAD_PDF_EXIT_STATUS = 4


class _RenderLimitError(ValueError):
    pass


def _check_page_size(width: int, height: int) -> None:
    if (
        min(width, height) <= 0
        or max(width, height) > _MAX_PAGE_SIDE
        or width * height > _MAX_PAGE_PIXELS
    ):
        raise _RenderLimitError("A page exceeds the supported dimensions.")


def _render_pdf(
    source: bytes,
    mode: str,
    images: int,
    pixels: int,
    jpeg_bytes: int,
) -> tuple[int, int, int, list[tuple[str, str]]]:
    rendered: list[tuple[str, str]] = []

    def add_image(
        page: PdfPage,
        label: str,
        scale: float,
        crop: tuple[float, float, float, float] = (0, 0, 0, 0),
    ) -> None:
        nonlocal pixels, jpeg_bytes
        width, height = (math.ceil(side * scale) for side in page.get_size())
        left, bottom, right, top = (math.ceil(amount * scale) for amount in crop)
        image_pixels = (width - left - right) * (height - bottom - top)
        if image_pixels > _MAX_IMAGE_PIXELS:
            raise _RenderLimitError(
                "A page image exceeds the supported size. Try page strips."
            )
        pixels -= image_pixels
        if pixels < 0:
            raise _RenderLimitError("The PDF images exceed the total pixel limit.")
        with (
            closing(
                page.render(scale=scale, crop=crop, limit_image_cache=True)
            ) as bitmap,
            bitmap.to_pil() as image,
            io.BytesIO() as output,
        ):
            image.save(output, "JPEG", quality=90)
            jpeg_bytes -= output.tell()
            if jpeg_bytes < 0:
                raise _RenderLimitError("The rendered images exceed 20 MiB in total.")
            rendered.append((label, base64.b64encode(output.getbuffer()).decode()))

    with PdfDocument(source) as document:
        document.init_forms()
        page_count = len(document)
        if not page_count:
            raise ValueError("Empty PDF")
        images -= page_count * (1 if mode == "pages" else 1 + _STRIPS)
        if images < 0:
            raise _RenderLimitError(
                "The PDFs would produce more than 20 images in total."
            )

        for index in range(page_count):
            with closing(document[index]) as page:
                page_width, page_height = page.get_size()
                width = math.ceil(page_width * _DPI_SCALE)
                height = math.ceil(page_height * _DPI_SCALE)
                _check_page_size(width, height)

                label = f"page {index + 1}"
                if mode == "pages":
                    add_image(page, label, _DPI_SCALE)
                    continue

                overview_scale = min(
                    _DPI_SCALE,
                    math.nextafter(_OVERVIEW_SIDE / max(page_width, page_height), 0.0),
                )
                add_image(page, f"{label} overview", overview_scale)
                strip_width = math.ceil(
                    width / (_STRIPS - _STRIP_OVERLAP * (_STRIPS - 1))
                )
                for strip in range(_STRIPS):
                    left = round(strip * (width - strip_width) / (_STRIPS - 1))
                    right = width - left - strip_width
                    add_image(
                        page,
                        f"{label}, overlapping strip {strip + 1} of {_STRIPS} from left to right",
                        _DPI_SCALE,
                        (
                            max(0.0, left - 0.5) / _DPI_SCALE,
                            0,
                            max(0.0, right - 0.5) / _DPI_SCALE,
                            0,
                        ),
                    )

    return images, pixels, jpeg_bytes, rendered


def _limit_memory() -> None:
    """Cap the worker's address space where the platform supports it.

    A crafted PDF can make PDFium allocate far beyond the rendered image limits; with
    the cap that fails here (_BAD_PDF_EXIT_STATUS) instead of exhausting the host's
    memory. An inherited limit that is already lower is kept.
    """
    try:
        import resource

        def lowered(limit: int) -> int:
            if limit == resource.RLIM_INFINITY:
                return _MAX_MEMORY_BYTES
            return min(limit, _MAX_MEMORY_BYTES)

        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (lowered(soft), lowered(hard)))
    except (ImportError, ValueError, OSError):
        pass


def main() -> int:
    _limit_memory()
    mode, images, pixels, jpeg_bytes = sys.argv[1:]
    try:
        result = _render_pdf(
            base64.b64decode(sys.stdin.buffer.read(), validate=True),
            mode,
            int(images),
            int(pixels),
            int(jpeg_bytes),
        )
    except _RenderLimitError as exc:
        print(exc)
        return _LIMIT_EXIT_STATUS
    except (PdfiumError, ValueError, OSError, OverflowError, MemoryError) as exc:
        # For the parent's log: these messages never quote the PDF's content.
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return _BAD_PDF_EXIT_STATUS
    json.dump(result, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
