"""deepagents file backend rooted in the host-managed workspace."""

from pathlib import Path

from deepagents.backends import FilesystemBackend
from langgraph.config import get_config
from uipath.runtime import get_workspace_path
from uipath.runtime.errors import UiPathRuntimeError

from uipath_langchain._utils._fallback_workspace import (
    WORKSPACE_ID_KEY,
    fallback_workspace,
)


class UiPathWorkspaceBackend(FilesystemBackend):
    """File backend that reads and writes the workspace of the current run.

    The root folder is looked up on every file operation, so one backend
    created when the graph is built follows the workspace of whichever run is
    executing. In a UiPath job the host persists that folder across suspend
    and resume. Outside a managed run each runtime gets its own temporary
    folder, which is not persisted and is deleted when the runtime is
    disposed.

    Args:
        virtual_mode: Resolve agent paths under the workspace root and block
            traversal outside it.
        max_file_size_mb: Largest file the grep fallback reads.
    """

    def __init__(self, *, virtual_mode: bool = True, max_file_size_mb: int = 10):
        super().__init__(virtual_mode=virtual_mode, max_file_size_mb=max_file_size_mb)

    @property
    def cwd(self) -> Path:
        """The current run's workspace, or the fallback folder outside one."""
        try:
            return get_workspace_path().resolve()
        except UiPathRuntimeError:
            return fallback_workspace(_run_key())

    @cwd.setter
    def cwd(self, value: Path) -> None:
        """Ignore assignments; the root always comes from the current run."""


def _run_key() -> str:
    try:
        configurable = get_config().get("configurable") or {}
    except RuntimeError:
        return ""
    return str(
        configurable.get(WORKSPACE_ID_KEY) or configurable.get("thread_id") or ""
    )
