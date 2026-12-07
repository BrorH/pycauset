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
    sharing delete (a temporary's name is removed once it is mapped), so a live process's file
    was deletable, and was deleted."""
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
