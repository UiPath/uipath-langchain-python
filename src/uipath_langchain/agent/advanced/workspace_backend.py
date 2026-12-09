"""deepagents file backend rooted in the host-managed workspace."""

import weakref
from pathlib import Path
from typing import Any

from deepagents.backends import FilesystemBackend
from langgraph.config import get_config
from uipath.runtime import get_workspace_path
from uipath.runtime.errors import UiPathRuntimeError

from uipath_langchain._utils._fallback_workspace import (
    FALLBACK_SCOPE_KEY,
    FallbackFolders,
    FallbackScope,
)


class UiPathWorkspaceBackend(FilesystemBackend):
    """File backend that reads and writes the workspace of the current run.

    The root folder is looked up on every file operation, so one backend
    created when the graph is built follows the workspace of whichever run is
    executing. In a UiPath job the host persists that folder across suspend
    and resume. Outside a managed run each LangGraph thread gets its own
    temporary folder per backend, which is not persisted. It is deleted when
    the runtime factory that ran it is disposed, when the backend is freed, or
    when the process exits.

    Args:
        virtual_mode: Resolve agent paths under the workspace root and block
            traversal outside it.
        max_file_size_mb: Largest file the grep fallback reads.
    """

    def __init__(self, *, virtual_mode: bool = True, max_file_size_mb: int = 10):
        super().__init__(virtual_mode=virtual_mode, max_file_size_mb=max_file_size_mb)
        self._fallback = FallbackFolders()
        weakref.finalize(self, self._fallback.release).atexit = False  # type: ignore[misc]

    @property
    def cwd(self) -> Path:
        """The current run's workspace, or the fallback folder outside one."""
        try:
            return get_workspace_path().resolve()
        except UiPathRuntimeError:
            configurable = _configurable()
            scope = configurable.get(FALLBACK_SCOPE_KEY)
            return self._fallback.folder(
                str(configurable.get("thread_id") or ""),
                scope if isinstance(scope, FallbackScope) else None,
            )

    @cwd.setter
    def cwd(self, value: Path) -> None:
        """Ignore assignments; the root always comes from the current run."""


def _configurable() -> dict[str, Any]:
    try:
        return get_config().get("configurable") or {}
    except RuntimeError:
        return {}
