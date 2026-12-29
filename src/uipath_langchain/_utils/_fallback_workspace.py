"""Temporary workspace folders for runs the host does not manage."""

import atexit
import logging
import os
import shutil
import tempfile
import threading
import weakref
from pathlib import Path

logger = logging.getLogger(__name__)

FALLBACK_SCOPE_KEY = "__uipath_fallback_scope"

# One fork hook for all live owners, without extending their lifetimes.
_owners: "weakref.WeakSet[FallbackFolders | FallbackScope]" = weakref.WeakSet()


class _ExitSweep:
    """Folders not deleted yet, so whatever is left goes when the process exits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: set[Path] = set()

    def after_fork(self) -> None:
        # The child needs the exit hook, but the parent still owns its folders.
        self._lock = threading.Lock()
        self._pending = set()
        # A thread holding an inherited lock may only exist in the parent.
        for owner in _owners:
            owner._lock = threading.Lock()

    def owns(self, folder: Path) -> bool:
        with self._lock:
            return folder in self._pending

    def track(self, folder: Path) -> None:
        with self._lock:
            self._pending.add(folder)

    def delete_later(self, folders: list[Path]) -> None:
        # A backend or scope inherited across fork may still name parent folders.
        with self._lock:
            folders = [folder for folder in folders if folder in self._pending]
        if folders:
            threading.Thread(
                target=self.delete,
                args=(folders,),
                name="uipath-workspace-cleanup",
            ).start()

    def delete(self, folders: list[Path]) -> None:
        for folder in folders:
            try:
                shutil.rmtree(folder)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("Could not delete workspace folder %s: %s", folder, exc)
                continue
            with self._lock:
                self._pending.discard(folder)

    def delete_all(self) -> None:
        with self._lock:
            folders = sorted(self._pending)
        self.delete(folders)


_sweep = _ExitSweep()
atexit.register(_sweep.delete_all)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_sweep.after_fork)


class FallbackFolders:
    """One backend's temporary folders, one per runtime factory and thread.

    A folder is created on first use and lasts until the runtime factory whose
    run created it is disposed, the backend is freed, or the process exits. A
    new runtime that resumes or continues the same thread under the same
    factory, as ``uipath dev`` does, still finds its files. Two factories that
    share a backend get separate folders, even on the same thread id.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._folders: dict[tuple["FallbackScope | None", str], Path] = {}
        _owners.add(self)

    def folder(self, thread_id: str, scope: "FallbackScope | None") -> Path:
        """Return the folder for ``scope`` and ``thread_id``, creating it on first use.

        An empty ``thread_id`` means no run is executing, for example while a
        graph is being built. That folder is made without a warning, because
        building a graph reads the backend's root even in a managed job.
        """
        key = (scope, thread_id)
        with self._lock:
            folder = self._folders.get(key)
            if folder is not None and _sweep.owns(folder):
                return folder
            folder = Path(tempfile.mkdtemp(prefix="uipath-workspace-")).resolve()
            _sweep.track(folder)
            self._folders[key] = folder
        if scope is not None:
            scope.add(self, thread_id, folder)
        if thread_id:
            logger.warning(
                "No managed workspace in this run. Agent files go to %s and are "
                "deleted when the runtime factory is disposed or the process exits.",
                folder,
            )
        return folder

    def forget(self, scope: "FallbackScope", thread_id: str, folder: Path) -> bool:
        """Drop ``scope``'s folder for ``thread_id`` if it is still ``folder``."""
        key = (scope, thread_id)
        with self._lock:
            if self._folders.get(key) != folder:
                return False
            del self._folders[key]
            return True

    def release(self) -> None:
        """Delete every folder, off the calling thread."""
        with self._lock:
            folders = list(self._folders.values())
            self._folders.clear()
        _sweep.delete_later(folders)


class FallbackScope:
    """The fallback folders created by one runtime factory's runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._created: list[tuple[FallbackFolders, str, Path]] = []
        _owners.add(self)

    def add(self, owner: FallbackFolders, thread_id: str, folder: Path) -> None:
        with self._lock:
            self._created.append((owner, thread_id, folder))

    def release(self) -> None:
        """Delete the folders this scope's runs created, off the calling thread."""
        with self._lock:
            created, self._created = self._created, []
        _sweep.delete_later(
            [
                folder
                for owner, thread_id, folder in created
                if owner.forget(self, thread_id, folder)
            ]
        )
