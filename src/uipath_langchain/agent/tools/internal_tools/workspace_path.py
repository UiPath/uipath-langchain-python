"""Resolve a model-supplied path inside an agent's workspace."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from langchain_core.tools import ToolException

_checked_reads: ContextVar[
    tuple[str, dict[str, bytes | None], dict[str, str]] | None
] = ContextVar("uipath_checked_workspace_reads", default=None)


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
def checking_workspace_reads(call_id: str) -> Iterator[None]:
    """Within it, what a check of tool call ``call_id`` read from a workspace file
    is what that call saves.

    A sibling tool call can write the file between the check and the save. A call
    nested in this one, from eval or a subagent, reads the file afresh.
    """
    current = _checked_reads.get()
    if current is not None and current[0] == call_id:
        yield
        return
    token = _checked_reads.set((call_id, {}, {}))
    try:
        yield
    finally:
        _checked_reads.reset(token)


def _virtual_path(file_path: str) -> str:
    return "/" + file_path.lstrip("/")


def record_checked_read(file_path: str, data: bytes | None) -> None:
    """Record the bytes a check read from ``file_path``; None when it found no file.

    Keyed by the path the call names, so a link retargeted since can't swap them.
    """
    current = _checked_reads.get()
    if current is not None:
        current[1].setdefault(_virtual_path(file_path), data)


def checked_read(file_path: str) -> tuple[bool, bytes | None]:
    """Whether a check read ``file_path`` here, and the bytes it read (None: no
    file).
    """
    current = _checked_reads.get()
    key = _virtual_path(file_path)
    if current is None or key not in current[1]:
        return False, None
    return True, current[1][key]


def refuse_save(file_path: str, reason: str) -> None:
    """Record that a check couldn't read ``file_path``, so the call must not save it."""
    current = _checked_reads.get()
    if current is not None:
        current[2].setdefault(_virtual_path(file_path), reason)


def refused_save(file_path: str) -> str | None:
    """Why a check here refused to let ``file_path`` be saved, if it did."""
    current = _checked_reads.get()
    return None if current is None else current[2].get(_virtual_path(file_path))
