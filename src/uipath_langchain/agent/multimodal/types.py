"""Types and constants for multimodal LLM input handling."""

from dataclasses import dataclass, field

MAX_FILE_SIZE_BYTES: int = 30 * 1024 * 1024  # 30MB


@dataclass(frozen=True)
class ImageFormat:
    """An image format: its file extensions and MIME types, canonical type first."""

    extensions: tuple[str, ...]
    mime_types: tuple[str, ...]


_PNG = ImageFormat(("png",), ("image/png",))
_JPEG = ImageFormat(("jpg", "jpeg"), ("image/jpeg", "image/jpg"))
_GIF = ImageFormat(("gif",), ("image/gif",))
_WEBP = ImageFormat(("webp",), ("image/webp",))
_TIFF = ImageFormat(("tif", "tiff"), ("image/tiff", "image/x-tiff"))
_BMP = ImageFormat(("bmp",), ("image/bmp", "image/x-bmp", "image/x-ms-bmp"))

_SENT_IMAGE_FORMATS = (_PNG, _JPEG, _GIF, _WEBP)
IMAGE_FORMATS = (*_SENT_IMAGE_FORMATS, _TIFF, _BMP)

IMAGE_MIME_TYPES: frozenset[str] = frozenset(
    mime_type for fmt in _SENT_IMAGE_FORMATS for mime_type in fmt.mime_types
)
TIFF_MIME_TYPES: frozenset[str] = frozenset(_TIFF.mime_types)
BMP_MIME_TYPES: frozenset[str] = frozenset(_BMP.mime_types)


@dataclass
class FileInfo:
    """File information for LLM file attachments."""

    url: str
    name: str
    mime_type: str
    masked_attachment_url: str | None = None
    attachment_id: str | None = None
    masked_attachment_id: str | None = None
    sent_mime_type: str | None = None
    """The type the file was sent to the model as, once it has been."""
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    rendered_pdf: bool = False
