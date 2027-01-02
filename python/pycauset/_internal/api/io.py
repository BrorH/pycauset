"""Files and NumPy: save / load, the .npy / .npz helpers, convert_file, to_numpy and its size guard."""
from __future__ import annotations

import io as _io
import os
import struct
import zipfile
from pathlib import Path
from typing import Any

import numpy as _np

from ...causet import CausalSet
from .. import dtypes as _dtypes
from .. import export_guard as _export_guard
from .. import persistence as _persistence
from ..coercion import byte_count as _byte_count
from ..context import native as _native
from ..debug import debug as _debug
from ..debug import debug_time as _debug_time
from ..debug import enabled as _debug_enabled
from ..debug import matrix_desc as _matrix_desc
from .construct import zeros


def set_export_max_bytes(limit: int | None) -> None:
    """Set the largest NumPy export, in bytes.

    `np.asarray(x)`, `np.array(x)` and `pycauset.to_numpy(x)` raise `MemoryError` for an export
    above this ceiling (RAM- and file-backed objects alike), and with or without one for an export
    that would not fit in free RAM. `to_numpy(x, allow_huge=True)` skips the ceiling.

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
    _native._set_numpy_export_max_bytes(engine_limit)  # the one ceiling (numpy_export_guard.hpp)


def to_numpy(obj: Any, *, allow_huge: bool = False, dtype: Any = None, copy: bool = True) -> Any:
    """A new NumPy array with the values of a matrix, vector or block matrix.

    `np.asarray(x)` does the same with the default arguments. The export is always a copy in
    memory: an array that would not fit in free RAM, or is above the `set_export_max_bytes`
    ceiling, raises. For a matrix larger than the memory, `save` it, turn the file into a `.npy`
    with `convert_file`, and open that with `np.load(path, mmap_mode="r")`.

    Parameters
    ----------
    obj : matrix, vector or BlockMatrix
        The object to export.
    allow_huge : bool
        Skip the ceiling, and the safety margin kept of the free RAM. An array larger than the
        memory the machine has free still raises.
    dtype : NumPy dtype or None
        The result's dtype (converted after the export; the guard counts both arrays).
    copy : bool
        Must be True: every export is a new array (NumPy raises for `copy=False` when a copy is
        needed, and so does this).

    Returns
    -------
    numpy.ndarray
        The values.

    Raises
    ------
    MemoryError
        The array does not fit in free RAM, or is above the ceiling.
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
    convert_file : a saved matrix as a .npy file, which NumPy can open without reading it whole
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
        (local time with its offset from UTC, ISO 8601: `2026-12-22T18:35:05+01:00`), `writer`
        (the PyCauset version, git commit in a source checkout, platform, machine, Python,
        NumPy, BLAS and sampler revision that wrote it, the machine's `cores` and `ram` in
        bytes, and the settings at the save: `memory_limit` in bytes, 0 for none, `lazy` and
        `threads`), `attrs` (the `attrs=` given to `save`; `{}` without) and `drawn` (where a
        causal set was drawn, `CausalSet.drawn`; None for anything else). A causal set adds
        `spacetime` and `representation` (`"points"`, `"points+bits"` or `"bits"`). Nothing in
        a file names you or your machine: no user or host name, no paths, no place.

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
    with the file come back with it. The first use of one checks the values it was computed
    from against the checksum `save` wrote (one read of the payload, then none: load itself reads
    none of it); a file whose values changed warns there and recomputes. The values themselves
    are checked only with `verify=True`: a file changed or damaged since (one flipped bit) then
    raises instead of loading as another matrix. Off by default: a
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


# The NumPy dtypes whose elements PyCauset stores byte for byte as NumPy does (bool is packed
# bits), by the engine's name: a .npy of one of them is mapped, not copied.
_MAPPABLE_NPY = frozenset(("float16", "float32", "float64", "int8", "int16", "int32", "int64",
                           "uint8", "uint16", "uint32", "uint64", "complex64", "complex128"))

# A stream's panel: the rows of about this many bytes are read or written at a time.
_PANEL_BYTES = 64 << 20


def _panel_rows(row_bytes: int) -> int:
    return max(1, _PANEL_BYTES // max(1, row_bytes))


def _npy_array(f: Any, path: str | Path | None = None, *, copy: bool = False) -> Any:
    """The array whose .npy header `f` is at, as a matrix or vector: mapped copy-on-write from the
    file `path` (`f` open on it) where the dtype is stored as NumPy stores it (and not `copy`),
    else read once from the stream into one new storage (placed as any new object), a panel of
    stored rows at a time, never the whole array in NumPy (a compressed .npz member, a stored one
    whose data is not aligned to its elements, a bool array, a byte-swapped or empty one)."""
    version = _np.lib.format.read_magic(f)
    read = _np.lib.format.read_array_header_1_0 if version == (1, 0) else _np.lib.format.read_array_header_2_0
    shape, fortran, dtype = read(f)
    if len(shape) not in (1, 2):
        raise ValueError("Only 1D or 2D arrays can be imported")
    vec = len(shape) == 1
    # The storage's shape: a Fortran-ordered matrix is stored as its transpose.
    srows, scols = (shape[0], 1) if vec else (shape[::-1] if fortran else shape)
    # Mapped only where the payload's offset keeps its elements aligned (a mapping starts on a page:
    # a stored .npz member's data follows its zip header at any byte, and the kernels read whole
    # elements; UBSan: a misaligned double).
    aligned = f.tell() % dtype.alignment == 0
    if path is not None and dtype.isnative and dtype.name in _MAPPABLE_NPY and srows * scols > 0 and aligned:
        out = _native._open_storage("vector" if vec else "dense", dtype.name, srows, scols,
                                    str(Path(path).resolve()), f.tell(), 0, 1.0, fortran and not vec, False)
        return out.copy() if copy else out
    native = dtype.newbyteorder("=")
    target = _dtypes.normalize_dtype(native, np_module=_np)
    if target is None:  # (pc.matrix's refusal: longdouble, clongdouble, strings, records were read as float64)
        raise TypeError(f"Unsupported NumPy dtype {dtype} for a pycauset object")
    store = zeros((srows,) if vec else (srows, scols), dtype=target)
    step = _panel_rows(scols * dtype.itemsize)
    for i in range(0, srows, step):
        k = min(step, srows - i)
        data = f.read(k * scols * dtype.itemsize)
        if len(data) != k * scols * dtype.itemsize:
            raise ValueError("the .npy payload is shorter than its header says")
        panel = _np.frombuffer(data, dtype=dtype).astype(native, copy=False)
        store[i:i + k] = panel if vec else panel.reshape(k, scols)
    return store.T if fortran and not vec else store


def _write_npy(obj: Any, f: Any, dtype: Any, staging: Any, path: Path, what: str) -> None:
    """`obj`'s values as a .npy (header, then payload) into `f` (the file `staging`, which will be
    `path`, or an archive's member in it), a panel of rows
    at a time: each panel exported by the engine (any class, dtype and view) and converted to
    `dtype`, so the object is read once and never held whole in NumPy. A transposed object is
    written as its stored rows, in Fortran order. A storage that is the payload byte for byte (a
    plain dense matrix or vector) is written by the engine straight from it (save's write: one
    copy, where a panel is copied three times; 1.95 GB 1.6 s against 2.3); any other matrix in its
    own dtype that the budget sends to a file is written out dense into the payload's section by
    the engine (once). The disk reserve is checked first."""
    if isinstance(obj, CausalSet):
        to_numpy(obj)  # its TypeError
    if not isinstance(obj, (_native.MatrixBase, _native.VectorBase, _native.BlockMatrix)):
        raise TypeError(f"not a PyCauset matrix or vector: {type(obj).__name__}")
    is_vector = isinstance(obj, _native.VectorBase)
    transposed = bool(getattr(obj, "is_transposed", lambda: False)())
    # Panels go along the stored rows: a transposed matrix's are its columns (Fortran order).
    src = obj.T if transposed else obj
    n, width = (int(obj.size), 1) if is_vector else tuple(src.shape)
    item = _export_guard._numpy_dtype(obj.dtype if dtype is None else dtype)
    header = {"descr": _np.lib.format.dtype_to_descr(item), "fortran_order": transposed and not is_vector,
              "shape": tuple(obj.shape)}
    handle, nbytes = _persistence._os_handle(staging.fileno()), n * width * item.itemsize
    _native._require_disk_room(handle, nbytes, what)
    head = _io.BytesIO()
    _np.lib.format.write_array_header_1_0(head, header)
    f.write(head.getvalue())
    if (f is staging and item.name in _MAPPABLE_NPY and item.name == str(src.dtype) and getattr(src, "scalar", 1.0) == 1
            and not src.is_conjugated() and _native._structure_of(src) in ("dense", "vector")
            and _native._storage_bytes(src) == nbytes):
        f.flush()
        _persistence._write_payload(src, staging.part, f.tell(), path)
        return
    step = _panel_rows(width * item.itemsize)
    with _native._file_plan(src, nbytes) as plan:
        _write_npy_values(src, f, dtype, item, staging, path, step, plan)


def _write_npy_values(src: Any, f: Any, dtype: Any, item: Any, staging: Any, path: Path, step: int,
                      plan: Any) -> None:
    """`_write_npy`'s payload for values that are not the storage's bytes, under its plan."""
    # Any other matrix in its own dtype: written out dense straight into the payload, each value
    # written once (a panel was a new storage first: past the memory a file of its own, 600).
    if (f is staging and not isinstance(src, _native.VectorBase) and item.name in _MAPPABLE_NPY
            and item.name == str(src.dtype)):
        f.flush()
        try:
            if _native._write_dense_section(src, str(staging.part), f.tell()):
                return
        except OSError as e:
            raise OSError(e.errno, e.strerror, str(path)) from None
    n = len(src)
    own = _export_guard._numpy_dtype(src.dtype)
    row = (src.shape[1] if len(src.shape) > 1 else 1) * (own.itemsize + (item.itemsize if item != own else 0))
    for i in range(0, n, step):
        panel = src[i:min(n, i + step)]
        if not plan.holds(panel, len(panel) * row):  # (its array, and the one converted to `dtype`)
            f.write(memoryview(_export_guard.own_values(panel, dtype)).cast("B"))


def load_npy(path: str | Path, *, mmap_mode: str | None = "c") -> Any:
    """Import a NumPy `.npy` file as a matrix (2-D) or vector (1-D).

    By default (``mmap_mode="c"``, NumPy's name: copy-on-write) a file of a numeric dtype is
    mapped, as `load` maps a `.pycauset` file: nothing is read or copied until it is used, and
    writes go to private copies of the pages they touch (the file never changes). The file must
    then stay unchanged while the result is in use: overwriting it in place (`np.save` to the
    same path truncates and rewrites it) makes later reads crash the process, as with NumPy's own
    memory maps; `pc.save_npy` replaces the file instead and is safe. With ``mmap_mode=None`` the
    values are copied into a new storage, read once. A bool array (stored as packed bits) or a
    byte-swapped one is always copied, a panel at a time (never the whole array in NumPy).

    Parameters
    ----------
    path : str or Path
        The `.npy` file.
    mmap_mode : "c" or None
        "c" (the default) maps the file copy-on-write; None copies the values.

    Returns
    -------
    matrix or vector
        Of the array's dtype (NumPy's dtype names; bool is a bit matrix).

    Raises
    ------
    ValueError
        The array is not 1-D or 2-D, or `mmap_mode` is neither "c" nor None.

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
    # Mapping is the default (MEMORY_PLAN §9 decision 2): the copy read and wrote a 1.95 GB file
    # again (1.96 s, its size twice on the disk; bug catalog 525). The copy is the engine's, from
    # its own mapping, whose read pages it lets go (537: a copy read through NumPy's mapping kept
    # every page it read on Windows).
    if mmap_mode not in (None, "c"):
        raise ValueError(f"mmap_mode must be 'c' (copy-on-write) or None, not {mmap_mode!r}")
    with open(path, "rb") as f:
        return _npy_array(f, path, copy=mmap_mode is None)


def load_npz(path: str | Path, *, key: str | None = None) -> Any:
    """Import one array of a NumPy `.npz` archive as a matrix (2-D) or vector (1-D).

    An array stored uncompressed (`np.savez`, `pc.save_npz`) is mapped copy-on-write from the
    archive, as `load_npy` maps a `.npy` file (the archive must then stay unchanged while the
    result is in use), where its data starts at a multiple of its element size in the archive
    (else it is read once, as a compressed one); a compressed one (`np.savez_compressed`) is decompressed into one new
    storage, a panel at a time.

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
    with zipfile.ZipFile(path) as z:
        members = {n[:-4] if n.endswith(".npy") else n: n for n in z.namelist()}
        if not members:
            raise ValueError(".npz archive is empty")
        use_key = key if key is not None else sorted(members)[0]
        if use_key not in members:
            raise KeyError(f"Key '{use_key}' not found in npz archive")
        member = z.getinfo(members[use_key])
        if member.compress_type == zipfile.ZIP_STORED:
            # The member's data starts after its local header (30 bytes, its name, its extra field).
            with open(path, "rb") as f:
                f.seek(member.header_offset + 26)
                name_len, extra_len = int.from_bytes(f.read(2), "little"), int.from_bytes(f.read(2), "little")
                f.seek(member.header_offset + 30 + name_len + extra_len)
                return _npy_array(f, path)
        with z.open(member) as f:
            return _npy_array(f)


def save_npy(obj: Any, path: str | Path, *, dtype: Any = None) -> Path:
    """Write a matrix or vector to a NumPy `.npy` file.

    The values are streamed into the file a panel of rows at a time (any class, dtype and view;
    a transposed matrix in Fortran order, as stored): the object is read once and never held
    whole in NumPy, so a file-backed matrix larger than the memory is written as one (past the
    memory a structured class or view in its own dtype is written out by the engine straight into
    the file, each value once). The file is
    replaced atomically when complete, so an object loaded from it with `load_npy` keeps its
    mapping of the old file.

    Parameters
    ----------
    obj : matrix or vector
        The object.
    path : str or Path
        The file: exactly this path (`numpy.save` appends `.npy` to a path without it).
    dtype : NumPy dtype or None
        The array's dtype in the file.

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
    [[guides/Numpy Integration.md|Numpy Integration]]
    """
    # A path first: open() takes an int (a bool) as a file descriptor, so save_npy(M, True) would write
    # into stdout and close it before Path(path) raised.
    path = Path(path)
    with _persistence.staged(path) as f:
        _write_npy(obj, f, dtype, f, path, "save_npy")
    return path


def save_npz(
    obj: Any,
    path: str | Path,
    *,
    dtype: Any = None,
    key: str = "array",
) -> Path:
    """Write a matrix or vector to a NumPy `.npz` archive (stored, uncompressed, as `np.savez`).

    The values are streamed into the archive as `save_npy` writes them: read once, never held
    whole in NumPy. `load_npz` maps the array back.

    Parameters
    ----------
    obj : matrix or vector
        The object.
    path : str or Path
        The archive: exactly this path (`numpy.savez` appends `.npz`).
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
    [[guides/Numpy Integration.md|Numpy Integration]]
    """
    # A path first: open() takes an int (a bool) as a file descriptor, so save_npz(M, True) would
    # write into stdout and close it before Path(path) raised.
    path = Path(path)
    with _persistence.staged(path) as f, zipfile.ZipFile(f, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        info = zipfile.ZipInfo(f"{key}.npy")  # (np.savez's member name)
        # The local header (30 bytes, the name, zip64's 20-byte extra field) padded by an extra
        # field of its own so the member's data starts on 64 bytes: load_npz can map it.
        pad = -(f.tell() + 30 + len(info.filename.encode()) + 20 + 4) % 64
        info.extra = struct.pack("<HH", 0x6370, pad) + bytes(pad)
        with z.open(info, "w", force_zip64=True) as member:
            _write_npy(obj, member, dtype, f, path, "save_npz")
    return path


def convert_file(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    dst_format: str | None = None,
    dtype: Any = None,
    npz_key: str | None = None,
) -> Path:
    """Convert a file between the `.pycauset`, `.npy` and `.npz` formats.

    One pass: the source is mapped (an uncompressed `.npy`, `.npz` member or `.pycauset`
    payload) and streamed into the destination, so neither is held whole in memory and nothing
    else is written.

    Parameters
    ----------
    src_path : str or Path
        The source; its suffix (`.pycauset`, `.npy`, `.npz`) gives its format.
    dst_path : str or Path
        The destination.
    dst_format : str or None
        `"pycauset"`, `"npy"` or `"npz"`; `None` takes it from `dst_path`'s suffix.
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
            save_npy(obj, dst, dtype=dtype)
        elif dst_fmt == "npz":
            save_npz(obj, dst, dtype=dtype, key=npz_key or "array")
        else:
            raise ValueError(f"Unsupported destination format: {dst_fmt}")
    finally:
        close = getattr(obj, "close", None)
        if callable(close):
            close()  # drops the storage; cannot fail

    return dst

