"""Saving and loading matrices, vectors and causal sets (`pc.save` / `pc.load`): the payload
written in place, derived values and their checksums, the sections of points and labels. The
container format is container.py."""
from __future__ import annotations

import contextlib
import math
import os
import re
import secrets
import socket
import stat
import time
import uuid
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..causet import CausalSet
from . import provenance as _provenance
from .container import (
    _ELEMENT_BITS,
    _HEADER_BYTES,
    _PAYLOAD_LAYOUT,
    _align_up,
    _container_header,
    _is_container,
    _metadata_block,
    _read_active_slot_and_typed_metadata,
)
from .context import native as _native
from .fs import replace as _replace


def _derived_for(meta: dict) -> str:
    """The object the saved derived values were computed for: shape, dtype, class and view. The
    payload checksum covers the bytes only: a file whose rows / cols were rewritten (3 x 3 to
    1 x 9, the same bytes) served the 3 x 3 matrix's norms and rank."""
    import json

    return json.dumps([meta.get("rows"), meta.get("cols"), meta.get("dtype"), meta.get("structure"),
                       meta.get("has_diagonal"), meta.get("view")], sort_keys=True)


def _engine_stamp(native: Any) -> str:
    """Identifies the engine build that computed saved derived values. Values
    from another build are not trusted: a fixed kernel must not keep serving old answers. The
    package version alone does not change in a source checkout, so the native module's size and
    modification time are part of it (a rebuild or reinstall drops saved values: they are
    recomputed on the next call)."""
    try:
        from .._version import version
    except ImportError:
        version = "unknown"
    native_file = getattr(native, "__file__", None)
    if not native_file:
        return f"{version}|unknown"
    st = os.stat(native_file)
    return f"{version}|{st.st_size}|{st.st_mtime_ns}"


def _os_handle(fd: int) -> int:
    """A descriptor's OS handle for the engine's positioned writes: the descriptor on POSIX, the
    Windows handle there (the engine and Python need not share a C runtime's descriptor table)."""
    if os.name == "nt":
        import msvcrt

        return int(msvcrt.get_osfhandle(fd))
    return int(fd)


def _save_target(path: str | os.PathLike[str]) -> Path:
    """Where a save writes: `path` itself, or the file a symbolic link there points to (a save
    replaces the file, not the link). Not `Path.resolve()` on every save: on Windows it opens the
    file to ask for its final name (0.25-0.4 ms, a tenth of a small save). A relative path stays
    relative: the staging file and the rename resolve it as `open` would, against the current
    directory. A path with `..` is resolved: `os.path.abspath` collapses `..` by text and the
    rename by following the directories, so `lnk/../x` would stage beside `lnk` and land
    beside its target, and `missing/../x` would stage and then fail to rename."""
    p = Path(path)
    if ".." in p.parts or p.is_symlink():  # one lstat
        p = p.resolve()
    return p


# A staging file's name: `.<target name>.<host>-<pid>.<random>.part`. The host and pid say who
# wrote it, so a save can delete the files a killed save on this machine left behind (`_sweep`).
_HOST = format(zlib.crc32(socket.gethostname().encode("utf-8", "replace")), "08x")
_STAGING = re.compile(r"^\..+\.([0-9a-f]{8})-(\d+)\.[0-9a-f]{16}\.part$")
_STARTED = time.time()  # (about) when this process started: the import
_swept: set[str] = set()


def _writer_alive(pid: int) -> bool:
    """Whether process `pid` on this machine still runs (POSIX). On Windows the writer's open
    handle refuses the delete instead (`_sweep`)."""
    if pid == os.getpid():
        return True
    if os.name == "nt":
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # another user's process
        return True
    return True


def _sweep(directory: Path) -> None:
    """Delete the staging files a killed save left in `directory` (kill -9, an OOM kill, a batch
    system's time limit, a power cut: the save never reached its cleanup), once per directory and
    process: only names of PyCauset's own pattern, written on this machine by a process that no
    longer runs, and older than this process. A save in progress elsewhere (another machine on a
    shared file system, a live process) is never touched."""
    key = os.path.abspath(directory)
    if key in _swept:
        return
    _swept.add(key)
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return
    for e in entries:
        m = _STAGING.match(e.name)
        if not m or m.group(1) != _HOST or _writer_alive(int(m.group(2))):
            continue
        try:
            if e.stat(follow_symlinks=False).st_mtime >= _STARTED:
                continue
            os.unlink(e.path)
        except OSError:  # gone meanwhile, or still open (Windows), or not ours to delete
            pass


def _create_staging(path: Path) -> tuple[int, Path]:
    """The staging file of a save: a new, uniquely named, hidden sibling of `path`
    (`.<name>.<host>-<pid>.<random>.part`), open for writing. It gets the permissions a new file
    gets there (mode 0666 less the umask, the directory's default ACL), or the file it will replace
    keeps its mode and group (a save over a shared 0644 file left it 0600: `mkstemp`'s mode). A
    missing directory is created (`save` creates the directories it needs); it is looked for only
    when the create fails, not on every save (Path.mkdir: 0.2 ms on Windows). A parent that is a
    file fails the create too (NotADirectoryError on POSIX); mkdir then raises what it raised
    before the create was tried first (FileExistsError)."""
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0) \
        | getattr(os, "O_CLOEXEC", 0)
    prefix = f".{path.name}.{_HOST}-{os.getpid()}."
    while True:
        part = path.parent / f"{prefix}{secrets.token_hex(8)}.part"
        try:
            fd = os.open(part, flags, 0o666)
        except FileExistsError:
            continue
        except (FileNotFoundError, NotADirectoryError):
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(part, flags, 0o666)
        break
    try:
        _sweep(path.parent)
        try:
            st = os.stat(path)
        except OSError:
            st = None
        if st is not None and os.name != "nt":
            os.fchmod(fd, stat.S_IMODE(st.st_mode))
            try:
                os.fchown(fd, -1, st.st_gid)
            except OSError:  # not a member of that group
                pass
    except BaseException:
        _abandon(fd, part)
        raise
    return fd, part


def _write_payload(obj: Any, handle: int, offset: int, path: Path) -> tuple[int, str]:
    """The engine's write of `obj`'s storage into the staging file: (bytes written, their
    checksum, computed in the same pass). A failed write is NumPy's OSError naming the target
    (a full disk: "[Errno 28] No space left on device: '<path>'")."""
    try:
        length, checksum = _native._write_payload(obj, handle, offset)
        return int(length), format(int(checksum), "016x")
    except OSError as e:
        raise OSError(e.errno, e.strerror, str(path)) from None


def _save_pending(obj: Any, part: Path, offset: int, fd: int, path: Path) -> tuple[int, str] | None:
    """A lazy product computed into the staging file's payload section at `offset` (530): its
    (bytes, checksum), or None when `obj`'s storage is not pending or its route did not take the
    section (then computed: save writes it as any storage, over the section's space)."""
    if not isinstance(obj, _native.MatrixBase) or not obj._pending:
        return None
    try:
        out = _native._save_pending(obj, str(part), offset)
    except OSError as e:
        raise OSError(e.errno, e.strerror, str(path)) from None
    if out is None:
        os.ftruncate(fd, offset)  # the section's space, given back before the storage is written
        return None
    return int(out[0]), format(int(out[1]), "016x")


def _write_all(fd: int, data: bytes) -> None:
    """os.write until every byte is written (it may write fewer)."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _fsync_dir(directory: Path) -> None:
    """Make a rename in `directory` durable (POSIX; Windows has no directory handles)."""
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _describe_section(o: Any) -> dict[str, Any]:
    """What `_open_section` needs to map a derived value's payload back: the same
    fields as a container's own metadata."""
    is_vector = isinstance(o, _native.VectorBase)
    rows, cols = (o.size, 1) if is_vector else (o.rows(), o.cols())
    scalar = getattr(o, "scalar", 1.0)
    desc: dict[str, Any] = {
        "structure": _native._structure_of(o),
        "dtype": str(o.dtype),
        "rows": int(rows),
        "cols": int(cols),
        "seed": int(getattr(o, "seed", 0)),
        "is_transposed": bool(o.is_transposed()),
        "is_conjugated": bool(o.is_conjugated()),
        "scalar": {"real": float(complex(scalar).real), "imag": float(complex(scalar).imag)},
    }
    if desc["structure"] == "triangular":
        desc["has_diagonal"] = bool(o.has_diagonal)
    return desc


def _open_section(desc: dict[str, Any], path: Path) -> Any:
    """A derived value's payload section mapped from the container (copy-on-write, as the
    container's own payload), or None when it does not match its description."""
    structure, dtype = desc["structure"], desc["dtype"]
    rows, cols = int(desc["rows"]), int(desc["cols"])
    transposed = bool(desc["is_transposed"])
    if structure in ("vector", "unit_vector"):
        srows, scols = rows, 1
    else:
        srows, scols = (cols, rows) if transposed else (rows, cols)
    sc = desc["scalar"]
    scalar = complex(float(sc["real"]), float(sc["imag"]))
    if scalar.imag == 0.0:
        scalar = scalar.real
    o = _native._open_storage(structure, dtype, srows, scols, str(path), int(desc["offset"]), int(desc["seed"]),
                                  scalar, transposed, bool(desc.get("has_diagonal", False)))
    if structure not in ("identity", "unit_vector"):  # (they store nothing: no bytes to check)
        if _native._storage_bytes(o) != int(desc["length"]):
            return None
        if format(int(_native._payload_checksum(o)), "016x") != desc["checksum"]:
            return None
    if desc["is_conjugated"]:
        o._restore_conjugated()
    return o


def _stamp(meta: dict[str, Any], attrs: dict[str, Any] | None) -> dict[str, Any]:
    """Every file's provenance: the writer record, the time and the user's attrs (`pc.info`)."""
    meta["writer"] = _provenance.writer()
    meta["created"] = _provenance.created()
    if attrs:
        meta["attrs"] = attrs
    return meta


def save(obj: Any, path: str | Path, *, keep_matrix: bool = False, attrs: dict[str, Any] | None = None) -> None:
    """Save a matrix or vector to a file (one file: the .pycauset container). A causal set of
    stored points saves its points (and the derived values of its causal matrix), its bits only
    with `keep_matrix` (the points then as a section of the same file). `attrs`: the user's
    metadata, checked before anything is written."""
    attrs = None if attrs is None else _provenance.user_attrs(attrs)
    path = _save_target(path)
    if isinstance(obj, _native.BlockMatrix):
        _save_grid(obj, path, attrs)
        return

    causet_obj: Any | None = None
    payload_obj = obj
    points_obj: Any | None = None  # a points set's points: the payload, or a section with its bits
    if isinstance(obj, CausalSet):  # its payload is the causal matrix, or its points
        causet_obj = obj
        obj._require_order()  # load trusts a saved order (no O(n^3) validation)
        payload_obj = obj.causal_matrix
        if obj._points is not None:
            points_obj = _native._points_matrix(obj._points)
            if keep_matrix:
                _native._build_bits(payload_obj)  # asked for: built here (no notice), if not yet
            else:
                payload_obj = points_obj  # built bits too are left out: they take n / (8 d) times the points' bytes

    # A lazy view over a causal matrix's bits (C +- C^T, the Pauli-Jordan operator, k * C) saves
    # its bits and its cells, as it pickles: written out, iΔ at n = 4000 was a 128 MB file over
    # 1 MB of bits (3.2 GB at n = 20,000). It loads back as the same lazy view.
    bit_view = _bit_view_record(payload_obj) if causet_obj is None else None
    if bit_view is not None:
        payload_obj = bit_view.pop("bits")
    # Other closure views read another object's storage; save their packed result.
    elif isinstance(payload_obj, _native.MatrixBase):
        payload_obj = _native._materialize_for_save(payload_obj)
    if not isinstance(payload_obj, (_native.MatrixBase, _native.VectorBase)):
        raise TypeError(f"save: not a PyCauset matrix or vector: {type(payload_obj).__name__}")

    # The staging file is unique to this call and the only file it ever deletes (fixed names
    # let two saves swap payloads, and saving to "x.raw_tmp" deleted the result).
    part: Path | None = None
    fd = -1
    try:
        # The storage version before anything is read: if it moves while the payload is copied
        # (another thread writes), the derived values are dropped.
        version_before = _native._storage_version(payload_obj)
        is_transposed = getattr(payload_obj, "is_transposed", False)
        if callable(is_transposed):
            is_transposed = is_transposed()

        is_conjugated = getattr(payload_obj, "is_conjugated", False)
        if callable(is_conjugated):
            is_conjugated = is_conjugated()

        if isinstance(payload_obj, _native.MatrixBase):
            rows, cols = payload_obj.rows(), payload_obj.cols()
        else:  # a vector
            rows, cols = payload_obj.size, 1  # the stored length (len of a transposed vector is 1)

        scalar = getattr(payload_obj, "scalar", 1.0)
        view: dict[str, Any] = {
            "is_transposed": bool(is_transposed),
            "is_conjugated": bool(is_conjugated),
        }
        if isinstance(scalar, complex):
            view["scalar"] = {"real": float(scalar.real), "imag": float(scalar.imag)}
        else:
            view["scalar"] = float(scalar)

        meta: dict[str, Any] = _stamp({
            "rows": int(rows),
            "cols": int(cols),
            "seed": int(getattr(payload_obj, "seed", 0)),
            "payload_uuid": uuid.uuid4().hex,
            "view": view,
            "payload_layout": {"kind": "raw_native", "params": {}},
        }, attrs)

        # Derived values (determinant, sums, norms, ...) of the
        # storage being saved, keyed by view: the payload is that storage's bytes as they are.
        # (Windows and closures were written out above into a new object, which has none.)
        # Object-valued ones (eigenvalue vectors, the inverse, eigenvectors, factorizations)
        # are written after the payload as sections of the same container.
        derived_objects: list[tuple[str, str, list[Any]]] = []
        # A points set's derived values are its causal matrix's (eigenvalues, sums, ...), whichever
        # payload carries the order: they are a function of the points.
        derived_source = causet_obj.causal_matrix if causet_obj is not None else payload_obj
        if isinstance(payload_obj, _native.MatrixBase):
            derived = [list(e) for e in _native._derived_cache_export(derived_source)]
            if derived:
                meta["derived"] = derived
            for key, sig, objs in _native._derived_cache_export_objects(derived_source):
                objs = [_native._materialize_for_save(o) if isinstance(o, _native.MatrixBase) else o
                        for o in objs]
                derived_objects.append((key, sig, objs))
            if derived or derived_objects:
                meta["derived_engine"] = _engine_stamp(_native)

        if causet_obj is not None:
            meta["object_type"] = "CausalSet"
            meta["n"] = int(causet_obj.n)
            meta["spacetime"] = {"type": type(causet_obj.spacetime).__name__,
                                 "args": causet_obj.spacetime._file_args()}
            meta["seed"] = int(causet_obj._seed)
            # A sprinkle's seed, or a random synthetic order's generator's (no coordinates).
            meta["seed_kept"] = bool(causet_obj._seed_kept)
            if getattr(causet_obj, "_density", None) is not None:  # a restricted set's (CausalSet.restrict)
                meta["density"] = float(causet_obj._density)
            if points_obj is not None:
                # "points": the payload is the n x d points; "points+bits": the payload is the
                # bits and the points are a section (desc in meta["points"]).
                meta["representation"] = "points+bits" if payload_obj is not points_obj else "points"
                if causet_obj._seed_kept:  # the sampler that drew these points from the seed
                    from ..spacetime import _sampler_version

                    meta["sampler"] = _sampler_version(causet_obj.spacetime)

        # Structure and dtype come straight from the object (one class per structure).
        structure = _native._structure_of(payload_obj)
        meta["structure"] = structure
        meta["dtype"] = str(payload_obj.dtype)
        meta["payload_layout"]["kind"] = _PAYLOAD_LAYOUT[structure]
        if bit_view is not None:
            meta["bit_view"] = bit_view
        if structure == "triangular":
            # The packed layout depends on it: a diagonal-including triangle loaded as strict
            # read shifted values.
            meta["has_diagonal"] = bool(payload_obj.has_diagonal)
        if "derived_engine" in meta:
            meta["derived_for"] = _derived_for(meta)


        # Write file: the payload at _HEADER_BYTES (the engine writes it straight into the file,
        # one copy), derived-value sections after it, then the metadata block, then the header,
        # once (the file system reads the gaps as zeros until then; the header used to be written
        # as zeros first and then patched slot by slot: five writes where two do).
        # A sibling file renamed over `path` (atomic): an object loaded from `path` keeps
        # reading its (copy-on-write) mapping of the old file, and a crash never leaves a
        # half-written container. The staging file is opened once for the whole write, and the
        # engine writes through the same handle: each open of it cost ~2.5 ms on Windows.
        payload_offset = _HEADER_BYTES
        fd, part = _create_staging(path)
        handle = _os_handle(fd)
        # Identities and unit vectors store nothing (load refuses a payload under them). One
        # loaded from a file mapped that file past its header, and the engine copied those bytes
        # (the old file's metadata block) in as a payload.
        # A lazy product is computed straight into its section (530): it is then the saved file's.
        computed = _save_pending(payload_obj, part, payload_offset, fd, path)
        if structure in ("identity", "unit_vector"):
            payload_length, payload_checksum = 0, format(int(_native._payload_checksum(payload_obj)), "016x")
        elif computed is not None:
            payload_length, payload_checksum = computed
        else:
            payload_length, payload_checksum = _write_payload(payload_obj, handle, payload_offset, path)
        if points_obj is not None and payload_obj is not points_obj:
            meta["points"] = _write_section(points_obj, handle, payload_offset + payload_length, path)
        labels = causet_obj._labels if causet_obj is not None else None
        if labels is not None and labels.dtype.kind == "U":  # names (a poset string's): in the metadata
            meta["label_names"] = labels.tolist()
        elif labels is not None:  # a relabelled set's labels, by index: an int64 section
            import pycauset as _pc

            import numpy as np

            labels_obj = _pc.vector(np.asarray(labels, dtype=np.int64))
            last = meta["points"] if "points" in meta else None
            after = int(last["offset"]) + int(last["length"]) if last else payload_offset + payload_length
            meta["labels"] = _write_section(labels_obj, handle, after, path)
        if "derived_engine" in meta and _native._storage_version(payload_obj) != version_before:
            # Written meanwhile: not this payload's.
            meta.pop("derived", None)
            del meta["derived_engine"]
            derived_objects = []
        # The payload's checksum, in every file: load verifies the payload against it (a flipped
        # bit loaded silently as another matrix, or another causal set), and trusts the derived
        # values only for these bytes. Computed in the copy: the bytes the file holds.
        meta["payload_checksum"] = payload_checksum
        end = payload_offset + payload_length
        for section in ("points", "labels"):
            if section in meta:
                end = max(end, int(meta[section]["offset"]) + int(meta[section]["length"]))
        if derived_objects:
            entries = []
            for key, sig, objs in derived_objects:
                parts = []
                for o in objs:
                    desc = _write_section(o, handle, end, path)
                    parts.append(desc)
                    end = int(desc["offset"]) + int(desc["length"])
                entries.append({"key": key, "signature": sig, "parts": parts})
            meta["derived_objects"] = entries
        staged, fd, staging, part = fd, -1, part, None  # _commit owns them now
        _commit(staged, staging, path, meta, payload_offset, payload_length, end)
        if computed is not None:
            _native._take_saved(payload_obj, str(path), payload_offset)
    finally:
        _abandon(fd, part)


def _complex_record(z: Any) -> dict[str, float]:
    z = complex(z)
    return {"real": z.real, "imag": z.imag}


def _complex_from(rec: Any, what: str) -> complex:
    if not (isinstance(rec, dict) and all(type(rec.get(k)) in (int, float) for k in ("real", "imag"))):
        raise ValueError(f"invalid file: the bit view's {what} must be a complex number (got {rec!r})")
    return complex(float(rec["real"]), float(rec["imag"]))


def _bit_view_record(obj: Any) -> dict[str, Any] | None:
    """A lazy view over a causal matrix's bits as a file records it: its bits (under "bits",
    the payload: a causal matrix sharing the view's storage), the closure's sign (0 for a cast
    view k * C), its cells and its own view (factor, transpose, conjugation); None for anything
    else, a written view included (`_bit_view_parts`)."""
    if not isinstance(obj, _native.MatrixBase):
        return None
    parts = _native._bit_view_parts(obj)
    if parts is None:
        return None
    bits, sign, one, zero, diag = parts
    rec = {
        "bits": bits,
        "structure": _native._structure_of(obj),
        "dtype": str(obj.dtype),
        "sign": int(sign),
        "one": _complex_record(one),
        "zero": _complex_record(zero),
        "scalar": _complex_record(obj.scalar),
        "is_transposed": bool(obj.is_transposed()),
        "is_conjugated": bool(obj.is_conjugated()),
    }
    if diag is not None:  # (a cast view's own diagonal; the metadata has no null)
        rec["diag"] = _complex_record(diag)
    return rec


def _bit_view_from(bits: Any, rec: Any) -> Any:
    """The inverse of `_bit_view_record`: the lazy view over the loaded bits."""
    if not isinstance(rec, dict):
        raise ValueError(f"invalid file: the bit view must be a map (got {rec!r})")
    sign, dtype = rec.get("sign"), rec.get("dtype")
    flags = (rec.get("is_transposed"), rec.get("is_conjugated"))
    if type(sign) is not int or sign not in (-1, 0, 1) or not isinstance(dtype, str) or \
            any(type(f) is not bool for f in flags):
        raise ValueError(f"invalid file: the bit view's sign, dtype or flags ({sign!r}, {dtype!r}, {flags!r})")
    if not (isinstance(bits, _native.MatrixBase) and _native._structure_of(bits) == "triangular"
            and str(bits.dtype) == "bool"):
        raise ValueError("invalid file: a bit view's payload must be a causal matrix's bits")
    diag = rec.get("diag")
    return _native._bit_view_from(bits, sign, _complex_from(rec.get("one"), "one"),
                                  _complex_from(rec.get("zero"), "zero"),
                                  None if diag is None else _complex_from(diag, "diagonal"), dtype,
                                  _complex_from(rec.get("scalar"), "factor"), *flags)


def _commit(fd: int, part: Path, path: Path, meta: dict, payload_offset: int, payload_length: int, end: int) -> None:
    """The metadata block after the last section (`end`), then the header, once; the staging
    file synced, closed and renamed over `path`. Owns `fd` and `part`: on an error both are gone."""
    try:
        meta_offset = _align_up(end, 16)
        block = _metadata_block(meta)
        os.lseek(fd, meta_offset, os.SEEK_SET)
        _write_all(fd, block)
        os.lseek(fd, 0, os.SEEK_SET)
        _write_all(fd, _container_header(payload_offset, payload_length, meta_offset, len(block), meta))
        # The container's bytes reach the disk before it replaces the old file, and the
        # rename itself after (only the staging copy was synced).
        os.fsync(fd)
    except BaseException:
        _abandon(fd, part)
        raise
    os.close(fd)
    try:
        _replace(part, path)  # also over a loaded (mapped) file on Windows (fs.py)
    except BaseException:
        _abandon(-1, part)
        raise
    _fsync_dir(path.parent)


@contextlib.contextmanager
def staged(path: str | Path) -> Iterator[Any]:
    """A binary file to write a whole file into (save_npy, save_npz): the staging file of `path`,
    synced and renamed over it once the block completes, deleted if it raises. An object mapped
    from the old file (load_npy) keeps reading it, where writing in place truncated it under the
    mapping (SIGBUS at the next read). The file's `part` attribute is the staging file's path (the
    engine writes a payload into it by name: save_npy)."""
    target = _save_target(path)
    fd, part = _create_staging(target)
    try:
        with os.fdopen(fd, "wb", closefd=False) as f:
            f.part = part
            yield f
        os.fsync(fd)
    except BaseException:
        _abandon(fd, part)
        raise
    os.close(fd)
    try:
        _replace(part, target)
    except BaseException:
        _abandon(-1, part)
        raise
    _fsync_dir(target.parent)


def _abandon(fd: int, part: Path | None) -> None:
    """A save that did not reach _commit: its staging file closed and deleted."""
    if fd >= 0:
        os.close(fd)  # Windows: an open file cannot be deleted
    if part is not None:
        try:
            part.unlink()
        except FileNotFoundError:
            pass


def _write_section(o: Any, handle: int, end: int, path: Path) -> dict[str, Any]:
    """`o` written as a section after `end` (64-byte aligned), described for `_open_section`."""
    offset = _align_up(end, 64)
    if _native._structure_of(o) in ("identity", "unit_vector"):  # (they store nothing)
        length, checksum = 0, format(int(_native._payload_checksum(o)), "016x")
    else:
        length, checksum = _write_payload(o, handle, offset, path)
    desc = _describe_section(o)
    desc.update(offset=offset, length=length, checksum=checksum)
    return desc


def _save_grid(grid: Any, path: Path, attrs: dict[str, Any] | None) -> None:
    """A block matrix: no payload of its own, one section per leaf (a nested grid's leaves
    too), and the grid (partitions, each leaf's section) in the metadata."""
    fd, part = _create_staging(path)
    try:
        handle = _os_handle(fd)
        end = _HEADER_BYTES

        def describe(g: Any) -> dict[str, Any]:
            nonlocal end
            leaves = []
            for r in range(g.block_rows):
                for c in range(g.block_cols):
                    leaf = g.get_block(r, c)
                    if isinstance(leaf, _native.BlockMatrix):
                        leaves.append({"block": describe(leaf)})
                        continue
                    bit_view = _bit_view_record(leaf)  # a lazy view over bits: its bits (as `save`)
                    written = bit_view.pop("bits") if bit_view else _native._materialize_for_save(leaf)
                    desc = _write_section(written, handle, end, path)
                    if bit_view:
                        desc["bit_view"] = bit_view
                    end = int(desc["offset"]) + int(desc["length"])
                    leaves.append(desc)
            return {"row_partitions": list(g.row_partitions), "col_partitions": list(g.col_partitions),
                    "dtype": str(g.dtype), "leaves": leaves}

        meta = _stamp({"matrix_type": "BLOCK", "rows": int(grid.rows()), "cols": int(grid.cols()),
                       "dtype": str(grid.dtype), "payload_uuid": uuid.uuid4().hex, "block": describe(grid)}, attrs)
        staged, fd, staging, part = fd, -1, part, None  # _commit owns them now
        _commit(staged, staging, path, meta, _HEADER_BYTES, 0, end)
    finally:
        _abandon(fd, part)


def _load_grid(desc: Any, path: Path, dtype: Any = None) -> Any:
    """A block matrix from its description (`_save_grid`): each leaf's section mapped back."""
    if not isinstance(desc, dict) or not all(k in desc for k in ("row_partitions", "col_partitions", "leaves")):
        raise ValueError("invalid file: a block matrix without its grid")
    nr, nc = len(desc["row_partitions"]) - 1, len(desc["col_partitions"]) - 1
    leaves = desc["leaves"]
    if nr < 1 or nc < 1 or not isinstance(leaves, list) or len(leaves) != nr * nc:
        raise ValueError("invalid file: the block grid does not match its partitions")
    out = []
    for d in leaves:
        if isinstance(d, dict) and "block" in d:
            leaf = _load_grid(d["block"], path, d["block"].get("dtype"))
        else:
            leaf = _open_section(d, path)
        if leaf is None:
            raise ValueError("invalid file: a block's payload does not match its checksum")
        if isinstance(d, dict) and "bit_view" in d:
            leaf = _bit_view_from(leaf, d["bit_view"])
        out.append(leaf)
    grid = _native.BlockMatrix([out[r * nc:(r + 1) * nc] for r in range(nr)], dtype)
    if (list(grid.row_partitions) != list(desc["row_partitions"])
            or list(grid.col_partitions) != list(desc["col_partitions"])):
        raise ValueError("invalid file: the blocks' shapes do not match the grid's partitions")
    return grid


def info(path: str | Path) -> dict[str, Any]:
    """What a `.pycauset` file holds and where it comes from, from its header and metadata only
    (no payload is read or mapped): `pc.info`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not _is_container(path):
        raise ValueError("unsupported file format (expected a .pycauset container)")
    slot, _, meta = _read_active_slot_and_typed_metadata(path)
    if meta.get("matrix_type") == "BLOCK":
        kind, structure = "block matrix", "block"
    elif meta.get("object_type") == "CausalSet":
        kind, structure = "causal set", meta.get("structure")
    else:
        structure = meta.get("structure")
        kind = "vector" if structure in ("vector", "unit_vector") else "matrix"
    bit_view = meta.get("bit_view") if isinstance(meta.get("bit_view"), dict) else None
    if bit_view is not None:  # a lazy view over a causal matrix's bits: the view's class and dtype
        structure = bit_view.get("structure")
    rows, cols = meta.get("rows"), meta.get("cols")
    out: dict[str, Any] = {
        "kind": kind,
        "shape": (meta.get("n"), meta.get("n")) if kind == "causal set"
        else (rows,) if kind == "vector" else (rows, cols),
        "dtype": "bool" if kind == "causal set" else bit_view.get("dtype") if bit_view else meta.get("dtype"),
        "structure": structure,
        "format": int(slot["format"]),
        "bytes": path.stat().st_size,
        "created": meta.get("created"),
        "writer": meta.get("writer"),
        "attrs": _provenance.restore_attrs(meta.get("attrs", {})),
    }
    if kind == "causal set":
        out["spacetime"] = meta.get("spacetime")
        out["representation"] = meta.get("representation", "bits")
    return out


def _file_identity(path: Path) -> tuple[int, ...]:
    """Which file `path` names now: a save renames a new file over it (a new file index, change
    and modification times), so two equal identities name the same unreplaced file."""
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def load(path: str | Path, *, verify: bool = False) -> Any:
    """Load a matrix or vector from a file (the .pycauset container only); `verify` checks
    the payload against its saved checksum (one read of it)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    # Load opens the path more than once (the header, then the engine's mapping of the payload
    # and its sections): a save of the same path in between renamed another file over it, and the
    # load mixed two files' parts ("checksum mismatch", "File smaller than expected").
    # The file the path names before and after: when a save replaced it meanwhile, the load is
    # read again, so it returns the old file or the new one, never parts of both. (Holding the file
    # open instead would make the saver's rename fail on Windows.)
    for _ in range(50):
        before = _file_identity(path)
        try:
            obj = _load_once(path, verify=verify)
        except Exception:
            if _file_identity(path) != before:
                continue
            raise
        if _file_identity(path) == before:
            return obj
    raise OSError(f"{path} was replaced by a save during each of 50 loads; load it once the saves stop")


def _load_once(path: Path, *, verify: bool) -> Any:
    if not _is_container(path):
        raise ValueError("unsupported file format (expected a .pycauset container)")

    active_slot, _, metadata = _read_active_slot_and_typed_metadata(path)
    if not isinstance(metadata, dict):
        raise ValueError("invalid file: metadata top-level is not a map")
    data_offset = int(active_slot["payload_offset"])

    matrix_type = metadata.get("matrix_type")

    if matrix_type == "BLOCK":
        if active_slot["format"] == 1:
            raise ValueError(f"{path} is a block matrix saved by PyCauset 0.8 (file format revision 1), whose "
                             "block layout this version does not read: load it with 0.8 and save its blocks "
                             "one by one, or save_npy the assembled matrix")
        return _load_grid(metadata.get("block"), path, metadata.get("dtype"))

    if "rows" not in metadata or "cols" not in metadata:
        raise ValueError("invalid file: missing rows/cols in typed metadata")

    # Integers, not anything int() takes: a string "2" is refused.
    if any(type(metadata[k]) is not int for k in ("rows", "cols")):
        raise ValueError(f"invalid file: rows / cols must be integers (got {metadata['rows']!r}, {metadata['cols']!r})")
    rows = int(metadata["rows"])
    cols = int(metadata["cols"])
    seed = metadata.get("seed", 0)
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError(f"invalid file: the seed must be a 64-bit integer (got {seed!r})")

    view = metadata.get("view", {})
    if not isinstance(view, dict):  # (a string loaded as no view: the factor was dropped)
        raise ValueError(f"invalid file: the view must be a map (got {view!r})")

    scalar = view.get("scalar", 1.0)
    if isinstance(scalar, dict) and "real" in scalar and "imag" in scalar:
        scalar = complex(float(scalar["real"]), float(scalar["imag"]))
    # A number (a string raised the binding's TypeError "incompatible function arguments").
    if type(scalar) not in (int, float, complex):
        raise ValueError(f"invalid file: the view's scalar factor must be a number (got {scalar!r})")

    flags = (view.get("is_transposed", False), view.get("is_conjugated", False))
    if any(type(f) is not bool for f in flags):  # ("yes" and 2 loaded transposed)
        raise ValueError(f"invalid file: the view's flags must be booleans (got {flags!r})")
    is_transposed, is_conjugated = flags

    payload_uuid = metadata.get("payload_uuid")
    if not isinstance(payload_uuid, str) or not payload_uuid:
        raise ValueError("invalid file: missing payload_uuid in typed metadata")


    # The header records the *logical* shape plus the view flags, while the rectangular
    # `_from_storage` constructors take the *storage* shape and then apply the transpose.
    # Swap for transposed views, otherwise A.T loaded back as A.
    storage_rows, storage_cols = (cols, rows) if is_transposed else (rows, cols)

    structure = metadata.get("structure")
    dtype = metadata.get("dtype")
    if not isinstance(structure, str) or structure not in _PAYLOAD_LAYOUT or not isinstance(dtype, str):
        raise ValueError(f"invalid file: unknown structure/dtype {structure!r}/{dtype!r}")
    if structure in ("vector", "unit_vector"):
        storage_rows, storage_cols = rows, 1
    elif structure not in ("dense", "identity") and rows != cols:
        raise ValueError(f"{structure} matrix requires rows == cols (got rows={rows}, cols={cols})")
    # The shape against the payload in exact integers, before the engine sizes the storage in
    # 64-bit arithmetic: cols = 2**61 + 6 of a 1 x 6 float64 file wrapped to 48 bytes, loaded, and
    # read past the payload (a segfault); a negative or 2**32-scale shape raised RuntimeError.
    # Every layout stores at least its elements (the strict triangle for the packed classes).
    if not (0 <= rows < 2**63 and 0 <= cols < 2**63):
        raise ValueError(f"invalid file: shape {(rows, cols)} out of range")
    width = _ELEMENT_BITS.get(dtype)
    if width is None:
        raise ValueError(f"invalid file: unknown dtype {dtype!r}")
    # A factor the dtype cannot carry: a complex one on real storage, a non-integer one on integer
    # storage (an int32 matrix under 0.5 loaded [[3, 4], [4, 5]], under nan or 1j zeros).
    c = complex(scalar)
    if (not dtype.startswith("complex") and c.imag != 0) or (
        dtype.startswith(("int", "uint")) and not (math.isfinite(c.real) and c.real == int(c.real) and c.imag == 0)
    ):
        raise ValueError(f"invalid file: the factor {scalar!r} on {dtype} storage")
    count = {"raw_dense": rows * cols, "raw_diagonal": rows, "raw_triangular": rows * (rows - 1) // 2}[
        _PAYLOAD_LAYOUT[structure]]
    need = (count * width + 7) // 8
    if dtype == "bool" and _PAYLOAD_LAYOUT[structure] == "raw_dense" and structure not in ("vector", "unit_vector"):
        # A dense bit matrix's stored rows are 512-bit aligned.
        need = storage_rows * ((storage_cols + 511) // 512) * 64
    # Identities and unit vectors store nothing: a payload under one is another file's header
    # edited (a dense matrix whose structure read "identity" loaded as the identity).
    if structure in ("identity", "unit_vector") and int(active_slot["payload_length"]) != 0:
        raise ValueError(
            f"invalid file: the payload is {active_slot['payload_length']} bytes, but a {structure} stores none"
        )
    if structure not in ("identity", "unit_vector") and need > int(active_slot["payload_length"]):
        raise ValueError(
            f"invalid file: the payload is {active_slot['payload_length']} bytes, but a {structure} "
            f"{dtype} matrix of shape {(rows, cols)} needs at least {need}"
        )
    try:
        obj = _native._open_storage(
            structure, dtype, storage_rows, storage_cols, str(path), data_offset, seed, scalar, is_transposed,
            bool(metadata.get("has_diagonal", False)),
        )
    except TypeError as e:  # a metadata value of a type the engine does not take
        raise ValueError(
            f"invalid file: the metadata's values do not open a {structure} {dtype} matrix ({e})"
        ) from None
    except RuntimeError as e:
        # A layout the check above bounds from below only (the bit classes' padding): the
        # storage does not fit the file (the engine raises RuntimeError "File smaller than expected").
        if "smaller than expected" not in str(e) and "too small" not in str(e):
            raise
        raise ValueError(
            f"invalid file: the payload is {active_slot['payload_length']} bytes, smaller than a {structure} "
            f"{dtype} matrix of shape {(rows, cols)} needs"
        ) from e

    # The payload must be exactly the storage the metadata describes: a shape larger than the
    # payload read the metadata block as values.
    # (Identity matrices and unit vectors store nothing: their payload is empty.)
    if structure not in ("identity", "unit_vector") and _native._storage_bytes(obj) != int(
        active_slot["payload_length"]
    ):
        raise ValueError(
            f"invalid file: the payload is {active_slot['payload_length']} bytes, but a {structure} "
            f"{dtype} matrix of shape {(rows, cols)} needs {_native._storage_bytes(obj)}"
        )

    if is_conjugated:  # _open_storage applies the transpose (and factor) itself
        obj._restore_conjugated()

    # The payload against the checksum saved with it: one flipped bit loaded without error as
    # another matrix (a causal set: another, usually not transitive, order). One read of the
    # payload; verify=False skips it (a file larger than RAM, opened for a few rows). Identity
    # matrices and unit vectors have no payload (their metadata has its CRC).
    saved = metadata.get("payload_checksum")
    checksum = None
    if verify and structure not in ("identity", "unit_vector"):
        if not isinstance(saved, str):
            raise ValueError(f"invalid file: {path} has no payload checksum (saved without one, or edited by hand); "
                             "load(path, verify=False) opens it unchecked")
        checksum = format(int(_native._payload_checksum(obj)), "016x")
        if checksum != saved:
            raise ValueError(f"invalid file: the payload of {path} does not match its checksum (changed or "
                             "damaged since it was saved); load(path, verify=False) opens it as it is")

    # A causal set of stored points: its points (the payload, or a section beside its bits).
    causet = None
    if metadata.get("object_type") == "CausalSet":
        causet = _load_causet(obj, metadata, path)
    # Derived values go to the object they were computed for: a causal set's causal matrix.
    target = causet.causal_matrix if causet is not None else obj

    derived = metadata.get("derived")
    derived_objects = metadata.get("derived_objects")
    if (
        (derived or derived_objects)
        and isinstance(obj, _native.MatrixBase)
        and metadata.get("derived_engine") == _engine_stamp(_native)
    ):
        # Only for the bytes they were computed from: a payload edited outside PyCauset (an
        # np.memmap in r+ mode) served the old determinant. One O(n^2) read (none more when
        # verified above), against the O(n^3) a saved determinant spares; files without a
        # checksum are not trusted.
        if checksum is None and saved is not None:
            checksum = format(int(_native._payload_checksum(obj)), "016x")
        if saved is not None and saved == checksum and metadata.get("derived_for") == _derived_for(metadata):
            if derived:
                _native._derived_cache_import(target, derived)
            # Sections: each part mapped and checked against its own checksum; an
            # entry with a part that does not match is dropped (recomputed when asked for).
            for entry in derived_objects or []:
                objs = [_open_section(desc, path) for desc in entry["parts"]]
                if all(o is not None for o in objs):
                    _native._derived_cache_import_objects(target, entry["key"], entry["signature"], objs)
        else:
            from .warnings import PyCausetStorageWarning, warn

            warn(f"{path}: the payload changed since it was saved, or its shape, dtype or view (or it "
                          "has no checksum); its saved derived values (determinant, norms, ...) are dropped and "
                          "will be recomputed",
                          PyCausetStorageWarning)

    if causet is None and "bit_view" in metadata:  # its bits are the payload: the view over them
        return _bit_view_from(obj, metadata["bit_view"])
    return causet if causet is not None else obj


def _load_causet(obj: Any, metadata: dict, path: Path) -> Any:
    """The causal set a container holds: its bits (`obj`), its points (`obj`, representation
    "points"), or both (representation "points+bits": the points a section)."""
    import numpy as np

    from ..spacetime import _SPACES, _rebuild

    st = metadata.get("spacetime", {})
    if st.get("type") not in _SPACES:
        raise ValueError(f"unsupported spacetime in file: {st.get('type')!r}")
    spacetime = _rebuild(st["type"], dict(st.get("args", {})))
    representation = metadata.get("representation")
    if representation in ("points", "points+bits"):
        if representation == "points":
            points, bits = obj, None
        else:
            points, bits = _open_section(metadata["points"], path), obj
            if points is None:
                raise ValueError(f"invalid file: the points of {path} do not match their checksum")
        P = _native._EmbeddedPoints(spacetime._native_spacetime(), np.asarray(points))
        seed = int(metadata["seed"]) if metadata.get("seed_kept", False) else None
        if seed is not None:
            from ..spacetime import _sampler_version

            sampler = metadata.get("sampler", 1)  # files before the sampler was recorded: version 1
            if sampler != _sampler_version(spacetime):
                # The points are kept; the seed is not, since this PyCauset's sprinkle(n, seed)
                # gives other points from it (c.seed would promise to make the set again).
                from .warnings import PyCausetStorageWarning, warn

                warn(f"{path}: its points were sprinkled with seed {seed} by sampler version {sampler}; this "
                     f"PyCauset samples with version {_sampler_version(spacetime)}, where that seed gives other "
                     f"points. "
                     f"The points are loaded as saved, without the seed (c.seed is None)", PyCausetStorageWarning)
                seed = None
        c = CausalSet._from_points(spacetime, P, seed, matrix=bits)
        _load_labels(c, metadata, path)
        return c
    # A set built from a matrix (written by save(), which only saves valid orders: no O(n^3)
    # validation on load).
    c = CausalSet(matrix=obj, spacetime=spacetime, validate=False)
    if metadata.get("seed_kept", False):
        c._seed, c._seed_kept = int(metadata["seed"]), True  # a random synthetic order's seed
        c._matrix = c._matrix._read_only_view()  # its source is the generator and the seed
    _load_labels(c, metadata, path)
    return c


def _load_labels(c: Any, metadata: dict, path: Path) -> None:
    """A set's labels (`c.labels`), when saved: the int64 section described by meta["labels"],
    or the names in meta["label_names"]
    (and a restricted set's density, meta["density"])."""
    import numpy as np

    if "density" in metadata:
        c._density = float(metadata["density"])

    if "label_names" in metadata:  # a poset string's names
        c._labels = np.array(metadata["label_names"], dtype=str)
        c._labels.flags.writeable = False
        return
    if "labels" not in metadata:
        return
    labels = _open_section(metadata["labels"], path)
    if labels is None:
        raise ValueError(f"invalid file: the labels of {path} do not match their checksum")
    c._labels = np.array(np.asarray(labels), dtype=np.int64)
    c._labels.flags.writeable = False
