"""Types and constants for multimodal LLM input handling."""

from dataclasses import dataclass, field

MAX_FILE_SIZE_BYTES: int = 30 * 1024 * 1024  # 30MB

MAX_REQUEST_FILES_SIZE_BYTES: int = 45 * 1024 * 1024
"""The most encoded file content one model call may carry, in bytes.

Agent Hub rejects an LLM request body over 50 MiB (``LlmProxyMaxRequestBodySize``);
this leaves 5 MiB for the prompt and the JSON around the files. A single file of
:data:`MAX_FILE_SIZE_BYTES` (40 MiB once base64-encoded) fits on its own.
"""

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
    headers: dict[str, str] = field(default_factory=dict, repr=False)
