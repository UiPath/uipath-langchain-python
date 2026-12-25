"""A fake attachment store for the inline media a guardrail check uploads."""

import base64
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from uipath.platform.orchestrator import AttachmentsService, JobsService

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def png(content: str) -> bytes:
    """Bytes with a PNG signature, distinct for each ``content``."""
    return PNG_SIGNATURE + content.encode()


def encoded(content: bytes) -> str:
    return base64.b64encode(content).decode()


def inline_image(content: str = "a card") -> dict[str, Any]:
    """An image as LangChain's standard block."""
    return {
        "type": "image",
        "base64": encoded(png(content)),
        "mime_type": "image/png",
    }


def mcp_image(content: str = "a card") -> dict[str, Any]:
    """An image as an MCP tool returns it."""
    return {"type": "image", "data": encoded(png(content)), "mimeType": "image/png"}


@dataclass
class FakeUploads:
    """What was uploaded, and what was linked to the job, in order."""

    job_key: str
    files: list[tuple[str, bytes]] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)
    folders: list[str | None] = field(default_factory=list)

    @property
    def client(self) -> Any:
        return SimpleNamespace(attachments=self, jobs=self)

    def upload(self, *, name: str, content: bytes, folder_key: str | None) -> UUID:
        key = uuid4()
        self.files.append((name, content))
        self.ids.append(str(key))
        self.folders.append(folder_key)
        return key

    def link_attachment(
        self, *, attachment_key: UUID, job_key: UUID, folder_key: str | None
    ) -> None:
        self.links.append((str(attachment_key), str(job_key)))
        self.folders.append(folder_key)


def patch_uploads(monkeypatch: pytest.MonkeyPatch) -> FakeUploads:
    """Point the SDK's upload and link calls at a fake, in a job of its own."""
    fake = FakeUploads(job_key=str(uuid4()))
    monkeypatch.setenv("UIPATH_JOB_KEY", fake.job_key)
    monkeypatch.setenv("UIPATH_URL", "https://example.com/org/tenant")
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "token")
    monkeypatch.setattr(
        AttachmentsService, "upload", lambda self, **kwargs: fake.upload(**kwargs)
    )
    monkeypatch.setattr(
        JobsService,
        "link_attachment",
        lambda self, **kwargs: fake.link_attachment(**kwargs),
    )
    return fake
