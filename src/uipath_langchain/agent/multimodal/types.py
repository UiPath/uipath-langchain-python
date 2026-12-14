"""Types and constants for multimodal LLM input handling."""

from dataclasses import dataclass

MAX_FILE_SIZE_BYTES: int = 30 * 1024 * 1024  # 30MB

# Claude (directly, on Bedrock or on Vertex AI) rejects an image wider or taller
# than 8000 px, and than 2000 px when the request holds more than 20 images.
# Other providers scale large images down to well under these sizes themselves.
MAX_IMAGE_SIDE_PX: int = 8000
MANY_IMAGES_MAX_SIDE_PX: int = 2000
MANY_IMAGES_THRESHOLD: int = 20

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
