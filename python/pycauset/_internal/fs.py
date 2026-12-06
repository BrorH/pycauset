"""File-system operations whose Windows behaviour differs from POSIX.

`replace(src, dst)` is `os.replace`, except that on Windows it also replaces a file that is
memory-mapped: a loaded object maps its file, and `os.replace` (MoveFileExW) onto a mapped target
fails with PermissionError (WinError 5) even though the engine opens files with FILE_SHARE_DELETE.
The fallback is the POSIX rename (FileRenameInfoEx with FILE_RENAME_FLAG_POSIX_SEMANTICS; Windows
10 1709+, NTFS): the name moves to the new file at once and the mapped old file lives on, unnamed,
until its last mapping closes, as on POSIX. The rename stays atomic.

`open_for_read(path)` is `open(path, "rb")`, except that on Windows the file is opened with
FILE_SHARE_DELETE, as the engine opens it: Python's `open` shares reading and writing only, so a
save renaming a new file over one being read (a load's header) failed with a sharing violation
(WinError 32).
"""

from __future__ import annotations

import os

__all__ = ["open_for_read", "replace"]


def replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    try:
        os.replace(src, dst)
    except PermissionError:
        if os.name != "nt":
            raise
        _posix_replace_nt(os.fspath(src), os.fspath(dst))


def _posix_replace_nt(src: str, dst: str) -> None:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.SetFileInformationByHandle.restype = wintypes.BOOL
    k32.SetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    DELETE = 0x00010000
    SHARE_ALL = 0x1 | 0x2 | 0x4  # READ | WRITE | DELETE
    OPEN_EXISTING = 3
    FILE_RENAME_INFO_EX = 22  # FILE_INFO_BY_HANDLE_CLASS::FileRenameInfoEx
    FLAGS = 0x1 | 0x2  # FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS

    h = k32.CreateFileW(src, DELETE, SHARE_ALL, None, OPEN_EXISTING, 0, None)
    if h is None or h == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # FILE_RENAME_INFO: Flags (4 bytes, padded to 8), RootDirectory (HANDLE, 8),
        # FileNameLength (bytes, 4), FileName (WCHAR[], not NUL-terminated; one spare WCHAR).
        name = os.path.abspath(dst)
        nbytes = len(name.encode("utf-16-le"))
        buf = ctypes.create_string_buffer(20 + nbytes + 2)
        ctypes.c_uint32.from_buffer(buf, 0).value = FLAGS
        ctypes.c_uint32.from_buffer(buf, 16).value = nbytes
        ctypes.memmove(ctypes.addressof(buf) + 20, name.encode("utf-16-le"), nbytes)
        if not k32.SetFileInformationByHandle(h, FILE_RENAME_INFO_EX, buf, len(buf)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        k32.CloseHandle(h)


def open_for_read(path: str | os.PathLike[str]):
    if os.name != "nt":
        return open(path, "rb")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    GENERIC_READ = 0x80000000
    SHARE_ALL = 0x1 | 0x2 | 0x4  # READ | WRITE | DELETE
    OPEN_EXISTING = 3
    h = k32.CreateFileW(os.fspath(path), GENERIC_READ, SHARE_ALL, None, OPEN_EXISTING, 0, None)
    if h is None or h == wintypes.HANDLE(-1).value:
        err = ctypes.get_last_error()
        if err in (2, 3):  # ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND
            raise FileNotFoundError(2, "No such file or directory", os.fspath(path))
        raise ctypes.WinError(err)
    try:
        fd = msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        k32.CloseHandle(h)
        raise
    return os.fdopen(fd, "rb")
