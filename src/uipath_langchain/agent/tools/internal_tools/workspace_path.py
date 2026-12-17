"""Resolve a model-supplied path inside an agent's workspace."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from langchain_core.tools import ToolException

_checked_reads: ContextVar[dict[Path, bytes | None] | None] = ContextVar(
    "uipath_checked_workspace_reads", default=None
)


def resolve_workspace_path(root: str | os.PathLike[str], file_path: str) -> Path:
    """Resolve a virtual path under ``root``, rejecting anything outside it.

    Containment is re-checked after ``resolve()``, which is what catches a
    symlink pointing out of the workspace.

    Raises:
        ToolException: When the path leaves the workspace.
    """
    virtual_path = file_path if file_path.startswith("/") else f"/{file_path}"
    if ".." in virtual_path or virtual_path.startswith("~"):
        raise ToolException(f"Path traversal is not allowed: {file_path!r}")

    resolved_root = Path(root).resolve()
    resolved = (resolved_root / virtual_path.lstrip("/")).resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ToolException(f"{file_path!r} is outside your workspace")
    return resolved


@contextmanager
def checking_workspace_reads() -> Iterator[None]:
    """Within it, what a check read from a workspace file is what a tool saves.

    A sibling tool call can write the file between the check and the save.
    """
    if _checked_reads.get() is not None:
        yield
        return
    token = _checked_reads.set({})
    try:
        yield
    finally:
        _checked_reads.reset(token)


def record_checked_read(path: Path, data: bytes | None) -> None:
    """Record the bytes a check read from ``path``; None when it found no file."""
    reads = _checked_reads.get()
    if reads is not None:
        reads.setdefault(path, data)


def checked_read(path: Path) -> tuple[bool, bytes | None]:
    """Whether a check read ``path`` here, and the bytes it read (None: no file)."""
    reads = _checked_reads.get()
    if reads is None or path not in reads:
        return False, None
    return True, reads[path]
