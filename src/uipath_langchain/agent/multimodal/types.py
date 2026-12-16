"""Types and constants for multimodal LLM input handling."""

from dataclasses import dataclass, field

MAX_FILE_SIZE_BYTES: int = 30 * 1024 * 1024  # 30MB

IMAGE_MIME_TYPES: set[str] = {
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
}

TIFF_MIME_TYPES: set[str] = {
    "image/tiff",
    "image/x-tiff",
}

BMP_MIME_TYPES: set[str] = {
    "image/bmp",
    "image/x-bmp",
    "image/x-ms-bmp",
}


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
