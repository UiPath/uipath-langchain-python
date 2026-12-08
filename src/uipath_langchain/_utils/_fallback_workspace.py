"""Temporary workspace folders for runs the host does not manage."""

import logging
import shutil
import tempfile
import threading
import weakref
from pathlib import Path

logger = logging.getLogger(__name__)

_folders: weakref.WeakKeyDictionary[object, dict[str, Path]] = (
    weakref.WeakKeyDictionary()
)
_lock = threading.Lock()


def fallback_workspace(owner: object, thread_id: str) -> Path:
    """Return the temporary folder of ``owner`` for a LangGraph thread.

    ``owner`` is the backend asking, so two graphs built with their own
    backends never share a folder, even on the same thread id. The folder is
    created on first use and lasts until ``owner`` is freed or the process
    exits, so a new runtime that resumes or continues the same thread in this
    process, as ``uipath dev`` does, still finds its files.

    An empty ``thread_id`` means no run is executing, for example while a graph
    is being built. That folder is made without a warning, because building a
    graph reads the backend's root even in a managed job.
    """
    with _lock:
        by_thread = _folders.get(owner)
        if by_thread is None:
            by_thread = _folders[owner] = {}
            weakref.finalize(owner, _delete, by_thread)
        folder = by_thread.get(thread_id)
        if folder is None:
            folder = Path(tempfile.mkdtemp(prefix="uipath-workspace-")).resolve()
            by_thread[thread_id] = folder
            if thread_id:
                logger.warning(
                    "No managed workspace in this run. Agent files go to %s "
                    "and are deleted when the agent's graph is discarded or the "
                    "process exits.",
                    folder,
                )
        return folder


def _delete(folders: dict[str, Path]) -> None:
    for folder in list(folders.values()):
        try:
            shutil.rmtree(folder)
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("Could not delete workspace folder %s: %s", folder, exc)
