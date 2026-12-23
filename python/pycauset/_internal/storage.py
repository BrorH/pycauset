"""Backing files: the engine's temporary-file names, the sweep of a storage root, and the
process's storage roots (`Runtime`)."""
from __future__ import annotations

import atexit
import os
import re
from collections.abc import Iterable
from pathlib import Path


def _normalize(path: Path) -> Path:
    return Path(path).expanduser().resolve()


# The engine names its temporary backing files <prefix>_<pid>_<n>.pycauset-tmp
# (StorageUtils.cpp). The sweep deletes only names of exactly that form, directly in the storage
# root: it used to delete every *.tmp / *.raw_tmp file below the root, recursively, whoever made
# it.
TEMP_SUFFIX = ".pycauset-tmp"
_TEMP_NAME = re.compile(r"^[A-Za-z0-9_]*?_(\d+)_\d+" + re.escape(TEMP_SUFFIX) + "$")


def is_temporary_file(path: Path) -> bool:
    """Whether `path` is a temporary backing file of the engine (by its name)."""
    return _TEMP_NAME.match(Path(path).name) is not None


def _iter_temp_files(storage_root: Path) -> Iterable[Path]:
    try:
        entries = list(os.scandir(storage_root))
    except OSError:
        return
    for entry in entries:
        if _TEMP_NAME.match(entry.name) is not None and entry.is_file(follow_symlinks=False):
            yield Path(entry.path)


def _windows_pid_running(pid: int) -> bool:
    """Whether a process with this pid is running (Windows): OpenProcess, then its exit code."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    if not 0 < pid < 2**32:
        return False
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED: it exists (another user's)
    try:
        code = wintypes.DWORD()
        return bool(k32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def _owned_by_live_other_process(path: Path) -> bool:
    """A temp file of another process that is still running is not ours to delete (several
    processes may share one storage directory). On Windows too: the engine opens its files
    sharing delete, so a live process's file was deletable, and was deleted. (A live process's
    temporary is marked delete pending on Windows: its name is listed until the process closes it,
    and deleting it fails, which the sweep skips.)"""
    m = _TEMP_NAME.match(path.name)
    if m is None:
        return False
    pid = int(m.group(1))
    if pid == os.getpid():
        return False
    if os.name == "nt":
        return _windows_pid_running(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by someone else
        return True
    except OSError:
        return False
    return True


def cleanup_storage(storage_root: Path) -> None:
    """Delete the engine's temporary files directly in `storage_root` whose process is gone,
    and this process's own. Nothing else is touched."""
    if not storage_root.exists():
        return

    root = _normalize(storage_root)
    for temp_path in list(_iter_temp_files(root)):
        if _owned_by_live_other_process(temp_path):
            continue  # another process sharing the directory is still using it
        try:
            temp_path.unlink()
        except OSError:
            # Best effort: a file in use (Windows) or already gone stays for the next sweep.
            pass


class Runtime:
    """The backing directory of this process and the sweeps of its temporary files (one
    instance, in settings.py; tests build private ones)."""

    def __init__(self) -> None:
        self._storage_root_cache: Path | None = None
        self._storage_roots_seen: set[Path] = set()

    def storage_root(self) -> Path:
        """The backing directory: `./.pycauset` of the working directory at import (fixed then,
        so a later chdir does not move it), or the one set. Not created here: the engine creates
        it with the first file-backed object (importing created it, and failed in a read-only
        working directory)."""
        if self._storage_root_cache is None:
            self._storage_root_cache = Path.cwd().resolve() / ".pycauset"
        self._storage_roots_seen.add(self._storage_root_cache)
        return self._storage_root_cache

    def set_default_root(self, root: Path) -> None:
        """The backing directory before any is used (`PYCAUSET_BACKING_DIR`): resolved, not created."""
        self._storage_root_cache = root.expanduser().resolve()

    def set_storage_root(self, root: Path) -> Path:
        """Set the directory used for auto-created backing files. Every root used is swept at
        exit (objects made before the switch keep their files in the old one)."""
        root = root.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self._storage_root_cache = root
        self._storage_roots_seen.add(root)
        # Remove stale temp files from previous runs in the new root.
        cleanup_storage(root)
        return root

    @staticmethod
    def has_own_temp_files(root: Path, live: list[str]) -> bool:
        """Whether objects of this process are file-backed in `root`. `live`: the engine's list of
        this process's live temporary files (`_live_temp_files`; on POSIX their names are no
        longer in the directory, so the directory cannot tell)."""
        try:
            return any(Path(name).resolve().parent == root for name in live)
        except OSError:
            return False

    def initial_cleanup(self) -> None:
        cleanup_storage(self.storage_root())

    def register_cleanup(self) -> None:
        def _finalize() -> None:
            # At exit there is no one to report to: a directory that cannot be read or a
            # file that cannot be deleted stays (the next import sweeps again).
            try:
                self.cleanup_all_roots()
            except OSError:
                pass

        atexit.register(_finalize)

    def cleanup_all_roots(self) -> None:
        """Sweep every storage root this process used: its own temporary files (Windows: objects
        still alive at exit keep theirs, and the next import's sweep gets them; POSIX removes a
        temporary file's name once it is mapped) and leftovers of crashed runs (on POSIX only
        from a crash between a file's creation and its mapping). Files of other live processes
        stay."""

        roots = set(self._storage_roots_seen)
        roots.add(self.storage_root())
        for root in roots:
            cleanup_storage(root)  # best effort per file (OSError handled inside)
