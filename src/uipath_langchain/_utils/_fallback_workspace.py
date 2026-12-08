"""Temporary workspace folders for runs the host does not manage."""

import atexit
import logging
import shutil
import tempfile
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

WORKSPACE_ID_KEY = "uipath_workspace_id"

_folders: dict[str, Path] = {}
_lock = threading.Lock()


def fallback_workspace(run_id: str) -> Path:
    """Return the temporary folder for ``run_id``, creating it on first use.

    An empty ``run_id`` means no run is executing, for example while a graph
    is being built. That folder is made without a warning, because building a
    graph reads the backend's root even in a managed job.
    """
    with _lock:
        folder = _folders.get(run_id)
        if folder is None:
            folder = Path(tempfile.mkdtemp(prefix="uipath-workspace-")).resolve()
            _folders[run_id] = folder
            if run_id:
                logger.warning(
                    "No managed workspace in this run. Agent files go to %s "
                    "and are deleted when the run ends.",
                    folder,
                )
        return folder


def release_fallback_workspace(run_id: str) -> None:
    """Delete the temporary folder of ``run_id``, if one was made.

    A folder that fails to delete stays registered, so a later release or the
    sweep at exit tries again.
    """
    with _lock:
        folder = _folders.get(run_id)
    if folder is None:
        return
    try:
        shutil.rmtree(folder)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not delete workspace folder %s: %s", folder, exc)
        return
    with _lock:
        if _folders.get(run_id) == folder:
            del _folders[run_id]


@atexit.register
def _release_all() -> None:
    for run_id in list(_folders):
        release_fallback_workspace(run_id)
