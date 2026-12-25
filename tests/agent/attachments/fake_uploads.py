"""Fake Orchestrator uploads: what a guardrail check stores inline media as."""

import base64
import uuid
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import pytest

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

UNSENDABLE: dict[str, dict[str, Any]] = {
    "url": {"type": "image_url", "image_url": {"url": "https://x.com/a.png?s=secret"}},
    "file-id": {"type": "file", "file": {"file_id": "file-secret"}},
}
"""Media that holds no bytes to upload."""


def png(text: str = "card") -> bytes:
    """Bytes with the PNG signature, different for each text."""
    return PNG_SIGNATURE + text.encode()


def b64(content: bytes) -> str:
    return base64.b64encode(content).decode()


def image_block(content: bytes, **extras: str) -> dict[str, Any]:
    """A standard image block, tagged with ``extras`` if there are any."""
    block = {"type": "image", "base64": b64(content), "mime_type": "image/png"}
    return {**block, "extras": extras} if extras else block


@dataclass
class Upload:
    id: str
    name: str
    content: bytes
    folder_key: str | None


@dataclass
class FakeUploads:
    uploads: list[Upload] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)
    """The attachment id and the job key of every link."""

    upload_error: Exception | None = None
    link_error: Exception | None = None

    @property
    def ids(self) -> list[str]:
        return [upload.id for upload in self.uploads]


def patch_uploads(
    monkeypatch: pytest.MonkeyPatch, *, job_key: str | None = None
) -> FakeUploads:
    """Record the SDK's attachment uploads and job links instead of sending them.

    The run has a job of its own, so no upload of another test is reused.
    """
    fake = FakeUploads()

    def upload(
        self: Any, *, name: str, content: bytes, folder_key: str | None = None
    ) -> uuid.UUID:
        if fake.upload_error is not None:
            raise fake.upload_error
        key = uuid4()
        fake.uploads.append(Upload(str(key), name, content, folder_key))
        return key

    def link_attachment(
        self: Any,
        *,
        attachment_key: uuid.UUID,
        job_key: uuid.UUID,
        folder_key: str | None = None,
    ) -> None:
        if fake.link_error is not None:
            raise fake.link_error
        fake.links.append((str(attachment_key), str(job_key)))

    monkeypatch.setenv("UIPATH_URL", "https://example.com/org/tenant")
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "token")
    monkeypatch.setenv("UIPATH_FOLDER_KEY", "folder")
    monkeypatch.setenv("UIPATH_JOB_KEY", job_key or str(uuid4()))
    monkeypatch.setattr(
        "uipath.platform.orchestrator.AttachmentsService.upload", upload
    )
    monkeypatch.setattr(
        "uipath.platform.orchestrator.JobsService.link_attachment", link_attachment
    )
    return fake
