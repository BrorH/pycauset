"""Files and NumPy: save / load, the .npy / .npz helpers, convert_file, to_numpy and its size guard."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as _np

from ...causet import CausalSet
from .. import export_guard as _export_guard
from .. import persistence as _persistence
from ..coercion import byte_count as _byte_count
from ..context import native as _native
from ..debug import debug as _debug
from ..debug import debug_time as _debug_time
from ..debug import enabled as _debug_enabled
from ..debug import matrix_desc as _matrix_desc
from .construct import matrix, vector


def set_export_max_bytes(limit: int | None) -> None:
    """Set the largest NumPy export, in bytes.

    `np.asarray(x)`, `np.array(x)` and `pycauset.to_numpy(x)` raise `MemoryError` for an export
    above this ceiling (RAM- and file-backed objects alike). Without a ceiling (the default) an
    export raises only when the new array would not fit in free RAM. `to_numpy(x, allow_huge=True)`
    skips the check.

    Parameters
    ----------
    limit : int or None
        The ceiling in bytes; `None` removes it.

    Raises
    ------
    TypeError
        `limit` is not an integer or None.
    ValueError
        `limit` is negative or not below 2**64.

    Examples
    --------
    import pycauset as pc

    pc.set_export_max_bytes(512 * 1024 * 1024)  # exports up to 512 MiB
    pc.set_export_max_bytes(None)               # back to the default

    See Also
    --------
    to_numpy : a NumPy array with the same values
    save_npy : export to a .npy file
    save_npz : export to a .npz archive
    [[guides/Numpy Integration.md|Numpy Integration]]
    """

    if limit is not None:
        limit = _byte_count(limit, "set_export_max_bytes")
    # The engine holds the ceiling as a signed 64-bit count: from 2**63 every export passes it
    # anyway (2**63 and 2**64 - 1 would be a raw pybind11 TypeError).
    engine_limit = None if limit is None else min(limit, 2**63 - 1)
    _native._set_numpy_export_max_bytes(engine_limit)  # the engine first: both or neither change
    _export_guard.set_max_bytes(limit)


def to_numpy(obj: Any, *, allow_huge: bool = False, dtype: Any = None, copy: bool = True) -> Any:
    """A new NumPy array with the values of a matrix, vector or block matrix.

    `np.asarray(x)` does the same with the default arguments. The export is a copy and is
    size-guarded: an array that would not fit in free RAM, or is above the
    `set_export_max_bytes` ceiling, raises unless `allow_huge=True`.

    Parameters
    ----------
    obj : matrix, vector or BlockMatrix
        The object to export.
    allow_huge : bool
        Skip the size guard (materialize into RAM on purpose).
    dtype : NumPy dtype or None
        The result's dtype (converted after the export; the guard counts both arrays).
    copy : bool
        Must be True: every export is a new array (NumPy raises for `copy=False` when a copy is
        needed, and so does this).

    Returns
    -------
    numpy.ndarray
        The values (a complex_float16 object exports as complex64; NumPy has no complex32).

    Raises
    ------
    MemoryError
        The size guard blocks the export.
    ValueError
        `copy=False`.
    TypeError
        `obj` is a CausalSet: it is not an array; export its causal matrix, `c.C` (the same for
        `save_npy`, `save_npz` and `convert_file`).

    Examples
    --------
    import pycauset as pc
    import numpy as np

    M = pc.zeros((3, 3), dtype="float32")
    arr = pc.to_numpy(M)
    assert isinstance(arr, np.ndarray) and arr.dtype == np.float32
    wide = pc.to_numpy(M, dtype=np.float64)

    See Also
    --------
    asarray : the same, under NumPy's asarray name
    save_npy : export to a .npy file
    set_export_max_bytes : the size guard of NumPy exports
    [[guides/Numpy Integration.md|Numpy Integration]]
    """
    if isinstance(obj, CausalSet):
        # Not NumPy's 0-d object array: save_npy / save_npz / convert_file (which export through
        # here) would write a pickled CausalSet that np.load refuses. CausalSet has no
        # __array__ raising instead: that would break object arrays and pandas columns of causal sets.
        raise TypeError("a CausalSet is not an array: export its causal matrix, c.C "
                        "(pc.to_numpy(c.C), pc.save_npy(c.C, path), np.asarray(c.C))")
    return _export_guard.export_to_numpy(obj, allow_huge=allow_huge, dtype=dtype, copy=copy)

def save(obj: Any, path: str | Path, *, keep_matrix: bool = False, attrs: dict | None = None) -> None:
    """Save a matrix, vector, block matrix or causal set to a `.pycauset` file.

    The file is a snapshot: the values (the engine writes the storage straight into the
    container), the class, dtype and view (its factor, transpose and conjugation; a closure
    view such as `C - C.T` or a slice is saved as its values, of its class), and the derived
    values computed so far (cached eigenvalues, inverses, extremes: they are not recomputed
    after `load`). A lazy result is
    saved with its values computed. The write is atomic: the file is replaced only once
    complete, and a later change to the object does not change the file.

    Parameters
    ----------
    obj : matrix, vector, BlockMatrix or CausalSet
        The object to save.
    path : str or Path
        The file. Missing directories on the way to it are created (NumPy's `np.save` raises
        FileNotFoundError there).
    keep_matrix : bool, optional
        For a causal set of stored points (`st.sprinkle`): also write its causal matrix's bits
        (built now if they are not), so a load skips building them. Off by default: the file
        holds the points, the spacetime, the seed and the derived values computed so far
        (eigenvalues, counts), and the bits take n / (8 d) times the points' bytes (62.5 GB
        against 32 MB at a million 4D points). No effect for other objects.
    attrs : dict, optional
        Your own metadata, kept in the file and read back by [`info`](pycauset.info.md) (the run's
        parameters, a description): string keys; values bool, int, float, complex, str, bytes, and
        lists and dicts of them. Checked before anything is written.

    Notes
    -----
    Every file also records where it comes from: the PyCauset version that wrote it (and its git
    commit in a source checkout), the date, the platform, NumPy, the BLAS and the sampler's
    revision ([`info`](pycauset.info.md)).

    A block matrix is one file like any other: each block a section of it, kept in its own class
    and dtype (never assembled), and `load` gives back the same grid. See
    [[internals/Block Matrices.md|Block Matrices]].

    Examples
    --------
    import pycauset as pc

    pc.save(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]), "data.pycauset")
    A = pc.matrix(((1.0, 0.0), (0.0, 1.0)))
    pc.save(pc.matrix(((A, A), (A, A))), "bm.pycauset")  # one file, a section per block
    pc.save(A, "run.pycauset", attrs={"n": 2, "note": "identity test"})

    See Also
    --------
    load : open a .pycauset file
    info : what a file holds, where it comes from and its attrs
    convert_file : convert between .pycauset, .npy and .npz
    save_npy : export to a .npy file
    materialize : compute a lazy result and store it
    [[guides/Saving and Loading Data.md|Saving and Loading Data]]
    [[guides/The PyCauset File Format.md|The PyCauset File Format]]
    """
    if isinstance(path, (str, os.PathLike)) and os.fspath(path) == "":
        # Path("") is "." (the working directory): the rename would fail with OSError EBUSY.
        raise FileNotFoundError(2, "No such file or directory", "")
    if _debug_enabled():
        _debug(f"save {_matrix_desc(obj)} -> {path}")
    with _debug_time(f"save -> {path}"):
        return _persistence.save(obj, path, keep_matrix=bool(keep_matrix), attrs=attrs)


def info(path: str | Path) -> dict:
    """What a `.pycauset` file holds and where it comes from, without loading it.

    Reads the file's header and metadata only (no values are read or mapped: instant for a file
    of any size).

    Parameters
    ----------
    path : str or Path
        A file written by [`save`](pycauset.save.md).

    Returns
    -------
    dict
        `kind` (`"matrix"`, `"vector"`, `"block matrix"` or `"causal set"`), `shape`, `dtype`,
        `structure`, `format` (the file format's revision), `bytes` (the file's size), `created`
        (UTC, ISO 8601), `writer` (the PyCauset version, git commit in a source checkout,
        platform, machine, Python, NumPy, BLAS and sampler revision that wrote it) and `attrs`
        (the `attrs=` given to `save`; `{}` without). A causal set adds `spacetime` and
        `representation` (`"points"`, `"points+bits"` or `"bits"`). Files written before format
        revision 2 have `created` and `writer` None.

    Raises
    ------
    FileNotFoundError
        `path` does not exist.
    ValueError
        `path` is not a `.pycauset` file, or is damaged.

    Examples
    --------
    import pycauset as pc

    pc.save(pc.identity(3), "eye.pycauset", attrs={"purpose": "example"})
    meta = pc.info("eye.pycauset")
    assert meta["shape"] == (3, 3) and meta["attrs"] == {"purpose": "example"}

    See Also
    --------
    save : write a .pycauset file (with `attrs=`)
    load : open a .pycauset file
    [[guides/The PyCauset File Format.md|The PyCauset File Format]]
    """
    return _persistence.info(path)


def load(path: str | Path, *, verify: bool = False) -> Any:
    """Open a `.pycauset` file: the matrix, vector, block matrix or causal set saved in it.

    The values are memory-mapped copy-on-write from the file, and the file is never changed:
    writing into the loaded object changes the object, not the file (save it to keep the
    change). The pages written that way are held in RAM (or swap), outside the memory reserve and
    the backing directory: to modify a loaded matrix larger than the free RAM, `pc.load(p).copy()`
    first (the copy is placed as a new object is, in a file if need be). Derived values saved
    with the file come back with it, once the values they were computed from are checked against
    the checksum `save` wrote (one read of the payload; a file whose values changed loads without
    them). The values themselves are checked only with `verify=True`: a file changed or damaged
    since (one flipped bit) then raises instead of loading as another matrix. Off by default: a
    load maps the file in a few milliseconds whatever its size, and the check is one full read (n =
    100,000 causal set: 0.33 s against 3 ms; NumPy's `.npy` files carry
    no checksum).

    Leave the file in place while the loaded object lives: deleting it, or replacing it with
    `save` (one step), is safe, but truncating it or rewriting it in place from another program
    ends the process with a bus error (SIGBUS) at the next read, as for any memory-mapped file
    (`np.load(mmap_mode="r")`).

    Parameters
    ----------
    path : str or Path
        The file.
    verify : bool
        Check the values against their checksum: one sequential read of the whole payload
        (pages that fit in RAM stay cached for what follows). `False` (the default) skips it and
        opens the file in O(1) time; a damaged payload then loads as it is.

    Returns
    -------
    matrix, vector, BlockMatrix or CausalSet
        The saved object, of the saved class and dtype, its values and its view (a closure view
        or a slice comes back as its values, with factor 1 and not transposed).

    Raises
    ------
    ValueError
        The file is not a valid `.pycauset` container, or (`verify=True`) its payload does not
        match its checksum, or it has none (written by an earlier build).
    FileNotFoundError, IsADirectoryError
        No such file; `path` is a directory.
    TypeError
        `verify` is not a bool.

    Notes
    -----
    A block matrix's children are read from the directory its manifest names; a missing child,
    or one whose payload id is not the pinned one, raises (snapshots are never mixed). `verify`
    applies to every child.

    Examples
    --------
    import pycauset as pc

    pc.save(pc.matrix(((1.0, 2.0), (3.0, 4.0))), "A.pycauset")
    A2 = pc.load("A.pycauset")
    assert A2.shape == (2, 2)
    A3 = pc.load("A.pycauset", verify=False)  # O(1): the payload is not read

    See Also
    --------
    save : write a .pycauset file
    load_npy : import a .npy file
    load_npz : import an array of a .npz archive
    convert_file : convert between .pycauset, .npy and .npz
    [[guides/Saving and Loading Data.md|Saving and Loading Data]]
    [[guides/The PyCauset File Format.md|The PyCauset File Format]]
    """
    if not isinstance(verify, (bool, _np.bool_)):  # a string such as "no" is truthy
        raise TypeError(f"load: verify must be True or False, not {type(verify).__name__} ({verify!r})")
    if isinstance(path, (str, os.PathLike)) and os.path.isdir(path):  # "unsupported file format"
        raise IsADirectoryError(21, "Is a directory", os.fspath(path))
    _debug(f"load {path}")
    with _debug_time(f"load <- {path}"):
        return _persistence.load(path, verify=bool(verify))


def _array_to_pycauset(arr: Any) -> Any:
    if not isinstance(arr, _np.ndarray):
        arr = _np.array(arr)

    if arr.ndim == 1:
        return vector(arr)
    if arr.ndim == 2:
        return matrix(arr)
    raise ValueError("Only 1D or 2D arrays can be imported")


# The NumPy dtypes whose elements PyCauset stores byte for byte as NumPy does (bool is packed
# bits), by the engine's name: a .npy of one of them is mapped, not copied.
_MAPPABLE_NPY = {**{n: n for n in ("float16", "float32", "float64", "int8", "int16", "int32", "int64",
                                   "uint8", "uint16", "uint32", "uint64")},
                 "complex64": "complex_float32", "complex128": "complex_float64"}


def load_npy(path: str | Path, *, mmap_mode: str | None = None) -> Any:
    # mmap_mode="c" maps the payload copy-on-write, as `load` maps a .pycauset: nothing is read
    # until it is used. The copy (the default) read and wrote a 1.95 GB file again (1.96 s, its
    # size twice on the disk; bug catalog 525). Mapping is not the default: `np.save` truncates
    # and rewrites a file in place (`save` writes a new file), so overwriting the .npy under a live
    # mapping ends the process with SIGBUS at the next read of an untouched page.
    """Import a NumPy `.npy` file as a matrix (2-D) or vector (1-D).

    By default the values are copied (read through a memory map of the file, so it need not fit
    in RAM twice). With ``mmap_mode="c"`` (NumPy's name: copy-on-write) a file of a numeric dtype is
    mapped instead, as `load` maps a `.pycauset` file: nothing is read or copied until it is
    used, and writes go to private copies of the pages they touch (the file never changes).
    The file must then stay unchanged while the result is in use: overwriting it (`np.save` to
    the same path) makes later reads crash the process, as with NumPy's own memory maps. A bool
    array (stored as packed bits) is always copied.

    Parameters
    ----------
    path : str or Path
        The `.npy` file.
    mmap_mode : None or "c"
        None copies the values; "c" maps the file copy-on-write (above).

    Returns
    -------
    matrix or vector
        Of the array's dtype (NumPy's dtype names; bool is a bit matrix).

    Raises
    ------
    ValueError
        The array is not 1-D or 2-D, or `mmap_mode` is neither None nor "c".

    Examples
    --------
    import numpy as np
    import pycauset as pc

    np.save("a.npy", np.arange(6.0).reshape(2, 3))
    assert pc.load_npy("a.npy").shape == (2, 3)

    See Also
    --------
    load_npz : import an array of a .npz archive
    save_npy : export to a .npy file
    load : open a .pycauset file
    convert_file : convert between .pycauset, .npy and .npz
    [[guides/Numpy Integration.md|Numpy Integration]]
    """
    if mmap_mode not in (None, "c"):
        raise ValueError(f"mmap_mode must be None or 'c' (copy-on-write), not {mmap_mode!r}")
    arr = _np.load(path, mmap_mode="r")
    if (isinstance(arr, _np.memmap) and arr.ndim in (1, 2) and arr.size > 0
            and arr.dtype.isnative and arr.dtype.name in _MAPPABLE_NPY
            and (arr.flags.c_contiguous or arr.flags.f_contiguous)):
        dtype, file = _MAPPABLE_NPY[arr.dtype.name], str(Path(path).resolve())
        offset, shape, transposed = int(arr.offset), arr.shape, not arr.flags.c_contiguous
        del arr  # (NumPy's mapping: the engine maps the payload itself)
        if len(shape) == 1:
            out = _native._open_storage("vector", dtype, shape[0], 1, file, offset, 0, 1.0, False, False)
        else:
            # Fortran order: the storage is the transpose.
            rows, cols = (shape[1], shape[0]) if transposed else shape
            out = _native._open_storage("dense", dtype, rows, cols, file, offset, 0, 1.0, transposed, False)
        # The copy is the engine's, from its own mapping, whose read pages it lets go (537: on
        # Windows, a copy read through NumPy's mapping kept every page it read in the process,
        # until the machine had 0.33 GB available).
        return out if mmap_mode == "c" else out.copy()
    return _array_to_pycauset(arr)


def load_npz(path: str | Path, *, key: str | None = None) -> Any:
    """Import one array of a NumPy `.npz` archive as a matrix (2-D) or vector (1-D).

    Parameters
    ----------
    path : str or Path
        The `.npz` archive.
    key : str or None
        The array's name; `None` takes the alphabetically first.

    Returns
    -------
    matrix or vector
        Of the array's dtype.

    Raises
    ------
    ValueError
        The archive is empty, or the array is not 1-D or 2-D.
    KeyError
        No array is named `key`.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    np.savez("bundle.npz", v=np.arange(4.0))
    assert pc.load_npz("bundle.npz", key="v").shape == (4,)

    See Also
    --------
    load_npy : import a .npy file
    save_npz : export to a .npz archive
    convert_file : convert between .pycauset, .npy and .npz
    [[guides/Numpy Integration.md|Numpy Integration]]
    """
    data = _np.load(path)
    keys = list(data.keys())
    if not keys:
        raise ValueError(".npz archive is empty")

    use_key = key if key is not None else sorted(keys)[0]
    if use_key not in data:
        raise KeyError(f"Key '{use_key}' not found in npz archive")
    arr = data[use_key]
    return _array_to_pycauset(arr)


def save_npy(obj: Any, path: str | Path, *, allow_huge: bool = False, dtype: Any = None) -> Path:
    """Write a matrix or vector to a NumPy `.npy` file, through the size-guarded export.

    Parameters
    ----------
    obj : matrix or vector
        The object.
    path : str or Path
        The file: exactly this path (`numpy.save` appends `.npy` to a path without it).
    allow_huge : bool
        Skip the export's size guard.
    dtype : NumPy dtype or None
        The array's dtype in the file. NumPy has no `complex_float16`: such an object is
        written as complex64 (and `load_npy` reads it back as `complex_float32`).

    Returns
    -------
    Path
        `path`.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    pc.save_npy(pc.matrix([ [1, 2], [3, 4] ]), "m.npy")
    assert np.load("m.npy").tolist() == [ [1, 2], [3, 4] ]

    See Also
    --------
    save_npz : export to a .npz archive
    load_npy : import a .npy file
    to_numpy : a NumPy array with the same values
    set_export_max_bytes : the size guard of NumPy exports
    [[guides/Numpy Integration.md|Numpy Integration]]
    """
    # A path first: open() takes an int (a bool) as a file descriptor, so save_npy(M, True) would write
    # into stdout and close it before Path(path) raised.
    path = Path(path)
    arr = to_numpy(obj, allow_huge=allow_huge, dtype=dtype)
    with open(path, "wb") as f:
        _native._require_disk_room(_persistence._os_handle(f.fileno()), arr.nbytes, "save_npy")  # the disk reserve
        _np.save(f, arr)
    return Path(path)


def save_npz(
    obj: Any,
    path: str | Path,
    *,
    allow_huge: bool = False,
    dtype: Any = None,
    key: str = "array",
) -> Path:
    """Write a matrix or vector to a NumPy `.npz` archive, through the size-guarded export.

    Parameters
    ----------
    obj : matrix or vector
        The object.
    path : str or Path
        The archive: exactly this path (`numpy.savez` appends `.npz`).
    allow_huge : bool
        Skip the export's size guard.
    dtype : NumPy dtype or None
        The array's dtype in the archive.
    key : str
        The array's name in the archive.

    Returns
    -------
    Path
        `path`.

    Examples
    --------
    import numpy as np
    import pycauset as pc

    pc.save_npz(pc.vector([1.0, 2.0]), "v.npz", key="v")
    assert np.load("v.npz")["v"].tolist() == [1.0, 2.0]

    See Also
    --------
    save_npy : export to a .npy file
    load_npz : import an array of a .npz archive
    set_export_max_bytes : the size guard of NumPy exports
    [[guides/Numpy Integration.md|Numpy Integration]]
    """
    # A path first: open() takes an int (a bool) as a file descriptor, so save_npz(M, True) would
    # write into stdout and close it before Path(path) raised.
    path = Path(path)
    arr = to_numpy(obj, allow_huge=allow_huge, dtype=dtype)
    with open(path, "wb") as f:  # at exactly `path` (np.savez appended ".npz")
        _native._require_disk_room(_persistence._os_handle(f.fileno()), arr.nbytes, "save_npz")  # the disk reserve
        _np.savez(f, **{key: arr})
    return Path(path)


def convert_file(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    dst_format: str | None = None,
    allow_huge: bool = False,
    dtype: Any = None,
    npz_key: str | None = None,
) -> Path:
    """Convert a file between the `.pycauset`, `.npy` and `.npz` formats.

    Parameters
    ----------
    src_path : str or Path
        The source; its suffix (`.pycauset`, `.npy`, `.npz`) gives its format.
    dst_path : str or Path
        The destination.
    dst_format : str or None
        `"pycauset"`, `"npy"` or `"npz"`; `None` takes it from `dst_path`'s suffix.
    allow_huge : bool
        Skip the export's size guard (NumPy destinations).
    dtype : NumPy dtype or None
        The dtype of a NumPy destination's array.
    npz_key : str or None
        The array to read from an `.npz` source (default: the alphabetically first) or its name
        in an `.npz` destination (default: `"array"`).

    Returns
    -------
    Path
        `dst_path`.

    Raises
    ------
    ValueError
        A format is not one of the three, or cannot be inferred from the suffix, or a `.pycauset`
        source fails `load`'s checks (its payload does not match its checksum, as `load`).
    TypeError
        `dtype` with a `.pycauset` destination (a snapshot keeps the source's dtype), or a
        `.pycauset` source holding a causal set with a NumPy destination (a causal set is not an
        array: `pc.save_npy(pc.load(src).C, dst)` writes its causal matrix).

    Examples
    --------
    import numpy as np
    import pycauset as pc

    pc.save(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]), "A.pycauset")
    pc.convert_file("A.pycauset", "A.npy")
    pc.convert_file("A.npy", "A_roundtrip.pycauset")
    np.savez("bundle.npz", vector0=np.arange(4.0))
    pc.convert_file("bundle.npz", "vec.pycauset", npz_key="vector0")

    See Also
    --------
    save : write a .pycauset file
    load : open a .pycauset file
    load_npy : import a .npy file
    save_npy : export to a .npy file
    [[guides/Saving and Loading Data.md|Saving and Loading Data]]
    """

    src = Path(src_path)
    dst = Path(dst_path)

    def _infer_format(p: Path, explicit: str | None, which: str) -> str:
        if explicit:
            return explicit.lower()
        suf = p.suffix.lower().lstrip(".")
        if suf in {"pycauset", "npy", "npz"}:
            return suf
        hint = "; provide dst_format" if which == "destination" else " (.pycauset, .npy or .npz)"
        raise ValueError(f"Could not infer the {which} format from {p}{hint}")

    src_fmt = _infer_format(src, None, "source")
    dst_fmt = _infer_format(dst, dst_format, "destination")
    if dst_fmt == "pycauset" and dtype is not None:
        # Not ignored silently: a .pycauset file keeps the source's dtype.
        raise TypeError("convert_file: dtype applies to .npy / .npz destinations only; cast first, "
                        "e.g. pc.save(pc.asarray(pc.load(src), dtype=...), dst)")

    obj = None
    try:
        if src_fmt == "pycauset":
            obj = load(src)
        elif src_fmt == "npy":
            obj = load_npy(src)
        elif src_fmt == "npz":
            obj = load_npz(src, key=npz_key)
        else:
            raise ValueError(f"Unsupported source format: {src_fmt}")

        if dst_fmt in ("npy", "npz") and isinstance(obj, CausalSet):
            # It wrote a 0-d object array (a pickled CausalSet) that np.load refuses.
            raise TypeError(f"convert_file: {src} holds a CausalSet, which is not an array; write its causal "
                            f"matrix with pc.save_{dst_fmt}(pc.load(src).C, dst)")
        if dst_fmt == "pycauset":
            save(obj, dst)
        elif dst_fmt == "npy":
            save_npy(obj, dst, allow_huge=allow_huge, dtype=dtype)
        elif dst_fmt == "npz":
            save_npz(obj, dst, allow_huge=allow_huge, dtype=dtype, key=npz_key or "array")
        else:
            raise ValueError(f"Unsupported destination format: {dst_fmt}")
    finally:
        close = getattr(obj, "close", None)
        if callable(close):
            close()  # drops the storage; cannot fail

    return dst

