"""Resolve a model-supplied path inside an agent's workspace."""

import os
from pathlib import Path

from langchain_core.tools import ToolException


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
