"""Temporary workspace folders for runs the host does not manage."""

import atexit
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
_pending: set[Path] = set()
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
            weakref.finalize(owner, _release, by_thread).atexit = False  # type: ignore[misc]
        folder = by_thread.get(thread_id)
        if folder is None:
            folder = Path(tempfile.mkdtemp(prefix="uipath-workspace-")).resolve()
            by_thread[thread_id] = folder
            _pending.add(folder)
            if thread_id:
                logger.warning(
                    "No managed workspace in this run. Agent files go to %s "
                    "and are deleted when the agent's graph is discarded or the "
                    "process exits.",
                    folder,
                )
        return folder


def _release(folders: dict[str, Path]) -> None:
    threading.Thread(
        target=_delete,
        args=(list(folders.values()),),
        name="uipath-workspace-cleanup",
    ).start()


def _delete(folders: list[Path]) -> None:
    for folder in folders:
        try:
            shutil.rmtree(folder)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Could not delete workspace folder %s: %s", folder, exc)
            continue
        with _lock:
            _pending.discard(folder)


@atexit.register
def _delete_pending() -> None:
    with _lock:
        folders = sorted(_pending)
    _delete(folders)
