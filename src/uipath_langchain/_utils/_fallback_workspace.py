"""Temporary workspace folders for runs the host does not manage."""

import atexit
import logging
import shutil
import tempfile
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_folders: dict[str, Path] = {}
_lock = threading.Lock()


def fallback_workspace(thread_id: str) -> Path:
    """Return the temporary folder for a LangGraph thread, creating it on first use.

    The folder lasts until the process exits, so a new runtime that resumes or
    continues the same thread in this process, as ``uipath dev`` does, still
    finds its files.

    An empty ``thread_id`` means no run is executing, for example while a graph
    is being built. That folder is made without a warning, because building a
    graph reads the backend's root even in a managed job.
    """
    with _lock:
        folder = _folders.get(thread_id)
        if folder is None:
            folder = Path(tempfile.mkdtemp(prefix="uipath-workspace-")).resolve()
            _folders[thread_id] = folder
            if thread_id:
                logger.warning(
                    "No managed workspace in this run. Agent files go to %s "
                    "and are deleted when the process exits.",
                    folder,
                )
        return folder


@atexit.register
def _delete_all() -> None:
    for folder in _folders.values():
        shutil.rmtree(folder, ignore_errors=True)
