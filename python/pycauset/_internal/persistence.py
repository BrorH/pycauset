from __future__ import annotations

import math
import os
import shutil
import struct
import tempfile
import uuid
import zlib
from pathlib import Path
from typing import Any, Protocol

from .fs import open_for_read as _open_for_read
from .fs import replace as _replace

_MAGIC = b"PYCAUSET"  # 8 bytes
_FORMAT_VERSION = 1
_ENDIAN_LITTLE = 1
_HEADER_BYTES = 4096
_SLOT_SIZE = 128
_SLOT_A_OFFSET = 16
_SLOT_B_OFFSET = _SLOT_A_OFFSET + _SLOT_SIZE
_METADATA_BLOCK_MAGIC = b"PCMB"
_METADATA_BLOCK_VERSION = 1
_METADATA_ENCODING_VERSION = 1

# On-disk payload layout per structure (metadata "payload_layout.kind").
_PAYLOAD_LAYOUT = {
    "dense": "raw_dense",
    "vector": "raw_dense",
    "unit_vector": "raw_dense",
    "identity": "raw_dense",
    "triangular": "raw_triangular",
    "symmetric": "raw_triangular",
    "antisymmetric": "raw_triangular",
    "hermitian": "raw_triangular",
    "skew_hermitian": "raw_triangular",
    "diagonal": "raw_diagonal",
}


# Bits per element of each dtype (bool is bit-packed).
_ELEMENT_BITS = {
    "bool": 1, "int8": 8, "uint8": 8, "int16": 16, "uint16": 16, "int32": 32, "uint32": 32,
    "int64": 64, "uint64": 64, "float16": 16, "float32": 32, "float64": 64,
    "complex_float16": 32, "complex_float32": 64, "complex_float64": 128,
}


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError("alignment must be a power of two")
    return (value + alignment - 1) & ~(alignment - 1)


class _Cursor:
    def __init__(self, data: bytes):
        self._data = data
        self._i = 0

    def remaining(self) -> int:
        return len(self._data) - self._i

    def take(self, n: int) -> bytes:
        if n < 0 or self._i + n > len(self._data):
            raise ValueError("truncated metadata payload")
        out = self._data[self._i : self._i + n]
        self._i += n
        return out

    def u8(self) -> int:
        return struct.unpack("<B", self.take(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.take(8))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.take(8))[0]


def _encode_key(key: str) -> bytes:
    if not isinstance(key, str):
        raise TypeError("metadata map keys must be strings")
    raw = key.encode("utf-8")
    if len(raw) > 0xFFFF:
        raise ValueError("metadata key too long")
    return struct.pack("<H", len(raw)) + raw


def _encode_value(value: Any) -> bytes:
    # Tags (v1):
    # 0x01 Bool, 0x02 I64, 0x03 U64, 0x04 F64, 0x05 String, 0x06 Bytes, 0x07 Array, 0x08 Map
    if isinstance(value, bool):
        return b"\x01" + struct.pack("<B", 1 if value else 0)

    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            return b"\x02" + struct.pack("<q", value)
        return b"\x03" + struct.pack("<Q", value)

    if isinstance(value, float):
        return b"\x04" + struct.pack("<d", value)

    if isinstance(value, str):
        raw = value.encode("utf-8")
        return b"\x05" + struct.pack("<I", len(raw)) + raw

    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        return b"\x06" + struct.pack("<I", len(raw)) + raw

    if isinstance(value, (list, tuple)):
        out = bytearray()
        out += b"\x07" + struct.pack("<I", len(value))
        for item in value:
            out += _encode_value(item)
        return bytes(out)

    if isinstance(value, dict):
        out = bytearray()
        keys = list(value.keys())
        for k in keys:
            if not isinstance(k, str):
                raise TypeError("metadata map keys must be strings")

        keys.sort()
        out += b"\x08" + struct.pack("<I", len(keys))
        for k in keys:
            out += _encode_key(k)
            out += _encode_value(value[k])
        return bytes(out)

    raise TypeError(f"unsupported metadata type: {type(value)!r}")


def _decode_value(cur: _Cursor) -> Any:
    tag = cur.u8()

    if tag == 0x01:
        return bool(cur.u8())
    if tag == 0x02:
        return cur.i64()
    if tag == 0x03:
        return cur.u64()
    if tag == 0x04:
        return cur.f64()
    if tag == 0x05:
        n = cur.u32()
        return cur.take(n).decode("utf-8")
    if tag == 0x06:
        n = cur.u32()
        return cur.take(n)
    if tag == 0x07:
        count = cur.u32()
        return [_decode_value(cur) for _ in range(count)]
    if tag == 0x08:
        count = cur.u32()
        out: dict[str, Any] = {}
        for _ in range(count):
            key_len = cur.u16()
            key = cur.take(key_len).decode("utf-8")
            out[key] = _decode_value(cur)
        return out

    raise ValueError(f"unknown metadata tag: 0x{tag:02x}")


def _encode_metadata_top_map(meta: dict[str, Any]) -> bytes:
    if not isinstance(meta, dict):
        raise TypeError("metadata must be a dict")
    return _encode_value(meta)


def _decode_metadata_top_map(payload: bytes) -> dict[str, Any]:
    cur = _Cursor(payload)
    value = _decode_value(cur)
    if cur.remaining() != 0:
        raise ValueError("trailing bytes in metadata payload")
    if not isinstance(value, dict):
        raise ValueError("top-level metadata must be a map")
    return value


def _pack_preamble() -> bytes:
    # 16 bytes total: 8 + 4 + 1 + 2 + 1
    return struct.pack(
        "<8sIBHB",
        _MAGIC,
        _FORMAT_VERSION,
        _ENDIAN_LITTLE,
        _HEADER_BYTES,
        0,
    )


def _pack_slot(
    *,
    generation: int,
    payload_offset: int,
    payload_length: int,
    metadata_offset: int,
    metadata_length: int,
    hot_offset: int,
    hot_length: int,
) -> bytes:
    head = struct.pack(
        "<QQQQQQQ",
        generation,
        payload_offset,
        payload_length,
        metadata_offset,
        metadata_length,
        hot_offset,
        hot_length,
    )
    crc = _crc32(head)
    tail = struct.pack("<I", crc) + (b"\x00" * 68)
    slot = head + tail
    if len(slot) != _SLOT_SIZE:
        raise AssertionError("slot size mismatch")
    return slot


def _unpack_slot(raw: bytes) -> dict[str, int]:
    if len(raw) != _SLOT_SIZE:
        raise ValueError("invalid slot length")
    fields = struct.unpack("<QQQQQQQ", raw[:56])
    expected_crc = struct.unpack("<I", raw[56:60])[0]
    actual_crc = _crc32(raw[:56])
    return {
        "generation": int(fields[0]),
        "payload_offset": int(fields[1]),
        "payload_length": int(fields[2]),
        "metadata_offset": int(fields[3]),
        "metadata_length": int(fields[4]),
        "hot_offset": int(fields[5]),
        "hot_length": int(fields[6]),
        "crc_ok": 1 if expected_crc == actual_crc else 0,
    }


def _is_container(path: Path) -> bool:
    try:
        with _open_for_read(path) as f:
            return f.read(len(_MAGIC)) == _MAGIC
    except OSError:
        return False


def _read_active_slot_and_typed_metadata(path: Path) -> tuple[dict[str, int], str, dict[str, Any]]:
    """Return (active_slot, active_slot_name, typed_metadata_map)."""
    file_size = path.stat().st_size
    with _open_for_read(path) as f:
        preamble = f.read(16)
        if len(preamble) != 16:
            raise ValueError("invalid file: truncated header")

        magic, version, endian, header_bytes, reserved = struct.unpack("<8sIBHB", preamble)
        if magic != _MAGIC:
            raise ValueError("invalid file: magic mismatch")
        if version != _FORMAT_VERSION:
            raise ValueError(f"unsupported format version: {version}")
        if endian != _ENDIAN_LITTLE:
            raise ValueError("unsupported endian marker")
        if header_bytes != _HEADER_BYTES:
            raise ValueError(f"unsupported header size: {header_bytes}")
        if reserved != 0:
            raise ValueError("invalid file: reserved header byte is non-zero")

        f.seek(_SLOT_A_OFFSET)
        slot_a = _unpack_slot(f.read(_SLOT_SIZE))
        f.seek(_SLOT_B_OFFSET)
        slot_b = _unpack_slot(f.read(_SLOT_SIZE))

        def _slot_valid(s: dict[str, int]) -> bool:
            if not s.get("crc_ok"):
                return False
            if s["payload_offset"] % 4096 != 0 or s["payload_offset"] < _HEADER_BYTES:
                return False  # (0 read the header as the payload: RuntimeError from the engine)
            if s["metadata_offset"] % 16 != 0:
                return False
            if s["payload_offset"] + s["payload_length"] > file_size:
                return False
            if s["metadata_offset"] + s["metadata_length"] > file_size:
                return False
            return True

        candidates: list[tuple[str, dict[str, int]]] = []
        if _slot_valid(slot_a):
            candidates.append(("A", slot_a))
        if _slot_valid(slot_b):
            candidates.append(("B", slot_b))
        if not candidates:
            raise ValueError("invalid file: no valid header slot")

        # Deterministic tie-break: generation desc, then slot name.
        active_name, active = max(candidates, key=lambda it: (it[1]["generation"], it[0]))

        f.seek(active["metadata_offset"])
        block = f.read(active["metadata_length"])
        if len(block) != active["metadata_length"]:
            raise ValueError("invalid file: truncated metadata block")

    if len(block) < 32:
        raise ValueError("invalid file: metadata block too small")
    if block[:4] != _METADATA_BLOCK_MAGIC:
        raise ValueError("invalid file: metadata block magic mismatch")

    block_version, encoding_version, reserved0 = struct.unpack("<III", block[4:16])
    if reserved0 != 0:
        raise ValueError("invalid file: metadata reserved field non-zero")
    if block_version != _METADATA_BLOCK_VERSION:
        raise ValueError(f"unsupported metadata block version: {block_version}")
    if encoding_version != _METADATA_ENCODING_VERSION:
        raise ValueError(f"unsupported metadata encoding version: {encoding_version}")

    payload_length = struct.unpack("<Q", block[16:24])[0]
    payload_crc32 = struct.unpack("<I", block[24:28])[0]
    reserved1 = struct.unpack("<I", block[28:32])[0]
    if reserved1 != 0:
        raise ValueError("invalid file: metadata reserved2 field non-zero")

    expected_total = 32 + payload_length
    if expected_total != len(block):
        raise ValueError("invalid file: metadata block length mismatch")

    payload = block[32:]
    if _crc32(payload) != payload_crc32:
        raise ValueError("invalid file: metadata payload checksum failed")

    typed_meta = _decode_metadata_top_map(payload)
    return active, active_name, typed_meta


def _read_new_container_metadata_and_offset(path: Path) -> tuple[dict[str, Any], int]:
    """The active slot's metadata and payload offset (one header reader, used by load)."""
    active, _, typed_meta = _read_active_slot_and_typed_metadata(path)
    if not isinstance(typed_meta, dict):
        raise ValueError("invalid file: metadata top-level is not a map")
    return typed_meta, int(active["payload_offset"])


class PersistenceDeps(Protocol):
    CausalSet: type
    native: Any  # the native module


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


def _metadata_block(meta: dict[str, Any]) -> bytes:
    """The metadata block: its 32-byte header (magic, versions, length, CRC) and the encoded map."""
    meta_payload = _encode_metadata_top_map(meta)
    block_header = (
        _METADATA_BLOCK_MAGIC
        + struct.pack("<III", _METADATA_BLOCK_VERSION, _METADATA_ENCODING_VERSION, 0)
        + struct.pack("<Q", len(meta_payload))
        + struct.pack("<I", _crc32(meta_payload))
        + struct.pack("<I", 0)
    )
    if len(block_header) != 32:
        raise AssertionError("metadata block header size mismatch")
    return block_header + meta_payload


def _container_header(payload_offset: int, payload_length: int, meta_offset: int, meta_length: int) -> bytes:
    """The container's first _HEADER_BYTES: the preamble, slot A (generation 1) and slot B
    (generation 0, the CRC-checked backup), zeros after."""
    slots = [
        _pack_slot(generation=g, payload_offset=payload_offset, payload_length=payload_length,
                   metadata_offset=meta_offset, metadata_length=meta_length, hot_offset=0, hot_length=0)
        for g in (1, 0)
    ]
    head = _pack_preamble() + slots[0] + slots[1]
    if len(head) != _SLOT_B_OFFSET + _SLOT_SIZE:
        raise AssertionError("container header layout mismatch")
    return head + b"\x00" * (_HEADER_BYTES - len(head))


def _save_target(path: str | os.PathLike[str]) -> Path:
    """Where a save writes: `path` itself, or the file a symbolic link there points to (a save
    replaces the file, not the link). Not `Path.resolve()` on every save: on Windows it opens the
    file to ask for its final name (0.25-0.4 ms, a tenth of a small save). A relative path stays
    relative: the staging file and the rename resolve it as `open` would, against the current
    directory. A path with `..` is resolved: mkstemp collapses `..` by text (`os.path.abspath`)
    and the rename by following the directories, so `lnk/../x` would stage beside `lnk` and land
    beside its target, and `missing/../x` would stage and then fail to rename."""
    p = Path(path)
    if ".." in p.parts or p.is_symlink():  # one lstat
        p = p.resolve()
    return p


def _create_staging(path: Path) -> tuple[int, Path]:
    """The staging file of a save: a new, uniquely named, hidden sibling of `path` (`.<name>.XXXX.part`),
    open for writing. A missing directory is created (`save` creates the directories it needs); it is
    looked for only when the create fails, not on every save (Path.mkdir: 0.2 ms on Windows). A parent
    that is a file fails the create too (NotADirectoryError on POSIX); mkdir then raises what it
    raised before the create was tried first (FileExistsError)."""
    try:
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    except (FileNotFoundError, NotADirectoryError):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    return fd, Path(name)


def _write_payload(obj: Any, handle: int, offset: int, path: Path, *, deps: Any) -> int:
    """The engine's write of `obj`'s storage into the staging file; a failed write is NumPy's
    OSError naming the target (a full disk: "[Errno 28] No space left on device: '<path>'")."""
    try:
        return int(deps.native._write_payload(obj, handle, offset))
    except OSError as e:
        raise OSError(e.errno, e.strerror, str(path)) from None


def _write_all(fd: int, data: bytes) -> None:
    """os.write until every byte is written (it may write fewer)."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _staging_file(directory: Path, prefix: str, suffix: str) -> Path:
    """A new, uniquely named file in `directory` (two saves never share one)."""
    fd, name = tempfile.mkstemp(dir=directory, prefix=prefix, suffix=suffix)
    os.close(fd)
    return Path(name)


def _fsync_dir(directory: Path) -> None:
    """Make a rename in `directory` durable (POSIX; Windows has no directory handles)."""
    if os.name == "nt":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _describe_section(o: Any, *, deps: PersistenceDeps) -> dict[str, Any]:
    """What `_open_section` needs to map a derived value's payload back: the same
    fields as a container's own metadata."""
    is_vector = isinstance(o, deps.native.VectorBase)
    rows, cols = (o.size, 1) if is_vector else (o.rows(), o.cols())
    scalar = getattr(o, "scalar", 1.0)
    desc: dict[str, Any] = {
        "structure": deps.native._structure_of(o),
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


def _open_section(desc: dict[str, Any], path: Path, *, deps: PersistenceDeps) -> Any:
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
    o = deps.native._open_storage(structure, dtype, srows, scols, str(path), int(desc["offset"]), int(desc["seed"]),
                                  scalar, transposed, bool(desc.get("has_diagonal", False)))
    if structure not in ("identity", "unit_vector") and deps.native._storage_bytes(o) != int(desc["length"]):
        return None
    if format(int(deps.native._payload_checksum(o)), "016x") != desc["checksum"]:
        return None
    if desc["is_conjugated"]:
        o._restore_conjugated()
    return o


def save(obj: Any, path: str | Path, *, deps: PersistenceDeps, keep_matrix: bool = False) -> None:
    """Save a matrix or vector to a file (one file: the .pycauset container). A causal set of
    stored points saves its points (and the derived values of its causal matrix), its bits only
    with `keep_matrix` (the points then as a section of the same file)."""
    # A BlockMatrix is saved by this function too (an internal path, not part of the public API
    # surface), in the same container.
    from .blockmatrix import BlockMatrix  # local import to avoid cycles
    from .thunks import ThunkBlock

    if isinstance(obj, BlockMatrix):
        path = Path(path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        _save_blockmatrix(obj, path, deps=deps, BlockMatrix=BlockMatrix, ThunkBlock=ThunkBlock)
        return
    path = _save_target(path)

    causet_obj: Any | None = None
    payload_obj = obj
    points_obj: Any | None = None  # a points set's points: the payload, or a section with its bits
    if isinstance(obj, deps.CausalSet):  # its payload is the causal matrix, or its points
        causet_obj = obj
        obj._require_order()  # load trusts a saved order (no O(n^3) validation)
        payload_obj = obj.causal_matrix
        if obj._points is not None:
            points_obj = deps.native._points_matrix(obj._points)
            if keep_matrix:
                deps.native._build_bits(payload_obj)  # asked for: built here (no notice), if not yet
            else:
                payload_obj = points_obj  # built bits too are left out: they take n / (8 d) times the points' bytes

    # Closure views read another object's storage; save their packed result.
    if isinstance(payload_obj, deps.native.MatrixBase):
        payload_obj = deps.native._materialize_for_save(payload_obj)
    if not isinstance(payload_obj, (deps.native.MatrixBase, deps.native.VectorBase)):
        raise TypeError(f"save: not a PyCauset matrix or vector: {type(payload_obj).__name__}")

    # The staging file is unique to this call and the only file it ever deletes (fixed names
    # let two saves swap payloads, and saving to "x.raw_tmp" deleted the result).
    part: Path | None = None
    fd = -1
    try:
        # The storage version before anything is read: if it moves while the payload is copied
        # (another thread writes), the derived values are dropped.
        version_before = deps.native._storage_version(payload_obj)
        is_transposed = getattr(payload_obj, "is_transposed", False)
        if callable(is_transposed):
            is_transposed = is_transposed()

        is_conjugated = getattr(payload_obj, "is_conjugated", False)
        if callable(is_conjugated):
            is_conjugated = is_conjugated()

        if isinstance(payload_obj, deps.native.MatrixBase):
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

        meta: dict[str, Any] = {
            "rows": int(rows),
            "cols": int(cols),
            "seed": int(getattr(payload_obj, "seed", 0)),
            "payload_uuid": uuid.uuid4().hex,
            "view": view,
            "payload_layout": {"kind": "raw_native", "params": {}},
        }

        # Derived values (determinant, sums, norms, ...) of the
        # storage being saved, keyed by view: the payload is that storage's bytes as they are.
        # (Windows and closures were written out above into a new object, which has none.)
        # Object-valued ones (eigenvalue vectors, the inverse, eigenvectors, factorizations)
        # are written after the payload as sections of the same container.
        derived_objects: list[tuple[str, str, list[Any]]] = []
        # A points set's derived values are its causal matrix's (eigenvalues, sums, ...), whichever
        # payload carries the order: they are a function of the points.
        derived_source = causet_obj.causal_matrix if causet_obj is not None else payload_obj
        if isinstance(payload_obj, deps.native.MatrixBase):
            derived = [list(e) for e in deps.native._derived_cache_export(derived_source)]
            if derived:
                meta["derived"] = derived
            for key, sig, objs in deps.native._derived_cache_export_objects(derived_source):
                objs = [deps.native._materialize_for_save(o) if isinstance(o, deps.native.MatrixBase) else o
                        for o in objs]
                derived_objects.append((key, sig, objs))
            if derived or derived_objects:
                meta["derived_engine"] = _engine_stamp(deps.native)

        if causet_obj is not None:
            meta["object_type"] = "CausalSet"
            meta["n"] = int(causet_obj.n)
            meta["spacetime"] = {"type": "MinkowskiDiamond", "args": {"dimension": causet_obj.spacetime.dimension()}}
            meta["seed"] = int(causet_obj._seed)
            meta["embedded"] = bool(causet_obj._embedded)
            # A random synthetic order keeps its generator's seed without coordinates.
            meta["seed_kept"] = bool(causet_obj._seed_kept)
            if getattr(causet_obj, "_density", None) is not None:  # a restricted set's (CausalSet.restrict)
                meta["density"] = float(causet_obj._density)
            if points_obj is not None:
                # "points": the payload is the n x d points; "points+bits": the payload is the
                # bits and the points are a section (desc in meta["points"]).
                meta["representation"] = "points+bits" if payload_obj is not points_obj else "points"

        # Structure and dtype come straight from the object (one class per structure).
        structure = deps.native._structure_of(payload_obj)
        meta["structure"] = structure
        meta["dtype"] = str(payload_obj.dtype)
        meta["payload_layout"]["kind"] = _PAYLOAD_LAYOUT[structure]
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
        payload_length = (0 if structure in ("identity", "unit_vector")
                          else _write_payload(payload_obj, handle, payload_offset, path, deps=deps))
        if points_obj is not None and payload_obj is not points_obj:
            offset = _align_up(payload_offset + payload_length, 64)
            length = _write_payload(points_obj, handle, offset, path, deps=deps)
            desc = _describe_section(points_obj, deps=deps)
            desc.update(offset=offset, length=length,
                        checksum=format(int(deps.native._payload_checksum(points_obj)), "016x"))
            meta["points"] = desc
        labels = causet_obj._labels if causet_obj is not None else None
        if labels is not None and labels.dtype.kind == "U":  # names (a poset string's): in the metadata
            meta["label_names"] = labels.tolist()
        elif labels is not None:  # a relabelled set's labels, by index: an int64 section
            import pycauset as _pc

            import numpy as np

            labels_obj = _pc.vector(np.asarray(labels, dtype=np.int64))
            last = meta["points"] if "points" in meta else None
            after = int(last["offset"]) + int(last["length"]) if last else payload_offset + payload_length
            offset = _align_up(after, 64)
            length = _write_payload(labels_obj, handle, offset, path, deps=deps)
            desc = _describe_section(labels_obj, deps=deps)
            desc.update(offset=offset, length=length,
                        checksum=format(int(deps.native._payload_checksum(labels_obj)), "016x"))
            meta["labels"] = desc
        if "derived_engine" in meta and deps.native._storage_version(payload_obj) != version_before:
            # Written meanwhile: not this payload's.
            meta.pop("derived", None)
            del meta["derived_engine"]
            derived_objects = []
        # The payload's checksum, in every file: load verifies the payload against it (a flipped
        # bit loaded silently as another matrix, or another causal set), and trusts the derived
        # values only for these bytes. One read of the payload just written.
        meta["payload_checksum"] = format(int(deps.native._payload_checksum(payload_obj)), "016x")
        end = payload_offset + payload_length
        for section in ("points", "labels"):
            if section in meta:
                end = max(end, int(meta[section]["offset"]) + int(meta[section]["length"]))
        if derived_objects:
            entries = []
            for key, sig, objs in derived_objects:
                parts = []
                for o in objs:
                    offset = _align_up(end, 64)
                    length = _write_payload(o, handle, offset, path, deps=deps)
                    desc = _describe_section(o, deps=deps)
                    desc.update(offset=offset, length=length,
                                checksum=format(int(deps.native._payload_checksum(o)), "016x"))
                    parts.append(desc)
                    end = offset + length
                entries.append({"key": key, "signature": sig, "parts": parts})
            meta["derived_objects"] = entries
        meta_offset = _align_up(end, 16)
        block = _metadata_block(meta)
        os.lseek(fd, meta_offset, os.SEEK_SET)
        _write_all(fd, block)
        os.lseek(fd, 0, os.SEEK_SET)
        _write_all(fd, _container_header(payload_offset, payload_length, meta_offset, len(block)))
        # The container's bytes reach the disk before it replaces the old file, and the
        # rename itself after (only the staging copy was synced).
        os.fsync(fd)
        closing, fd = fd, -1
        os.close(closing)
        _replace(part, path)  # also over a loaded (mapped) file on Windows (fs.py)
        part = None
        _fsync_dir(path.parent)

    finally:
        if fd >= 0:
            os.close(fd)  # Windows: an open file cannot be deleted
        if part is not None:
            try:
                part.unlink()
            except FileNotFoundError:
                pass


def _file_identity(path: Path) -> tuple[int, ...]:
    """Which file `path` names now: a save renames a new file over it (a new file index, change
    and modification times), so two equal identities name the same unreplaced file."""
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def load(path: str | Path, *, deps: PersistenceDeps, verify: bool = False) -> Any:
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
            obj = _load_once(path, deps=deps, verify=verify)
        except Exception:
            if _file_identity(path) != before:
                continue
            raise
        if _file_identity(path) == before:
            return obj
    raise OSError(f"{path} was replaced by a save during each of 50 loads; load it once the saves stop")


def _load_once(path: Path, *, deps: PersistenceDeps, verify: bool) -> Any:
    if not _is_container(path):
        raise ValueError("unsupported file format (expected a .pycauset container)")

    active_slot, _, metadata = _read_active_slot_and_typed_metadata(path)
    if not isinstance(metadata, dict):
        raise ValueError("invalid file: metadata top-level is not a map")
    data_offset = int(active_slot["payload_offset"])

    matrix_type = metadata.get("matrix_type")

    if matrix_type == "BLOCK":
        from .blockmatrix import BlockMatrix
        return _load_blockmatrix(path, metadata, deps=deps, BlockMatrix=BlockMatrix, verify=verify)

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
        obj = deps.native._open_storage(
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
    if structure not in ("identity", "unit_vector") and deps.native._storage_bytes(obj) != int(
        active_slot["payload_length"]
    ):
        raise ValueError(
            f"invalid file: the payload is {active_slot['payload_length']} bytes, but a {structure} "
            f"{dtype} matrix of shape {(rows, cols)} needs {deps.native._storage_bytes(obj)}"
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
        checksum = format(int(deps.native._payload_checksum(obj)), "016x")
        if checksum != saved:
            raise ValueError(f"invalid file: the payload of {path} does not match its checksum (changed or "
                             "damaged since it was saved); load(path, verify=False) opens it as it is")

    # A causal set of stored points: its points (the payload, or a section beside its bits).
    causet = None
    if metadata.get("object_type") == "CausalSet":
        causet = _load_causet(obj, metadata, path, deps=deps)
    # Derived values go to the object they were computed for: a causal set's causal matrix.
    target = causet.causal_matrix if causet is not None else obj

    derived = metadata.get("derived")
    derived_objects = metadata.get("derived_objects")
    if (
        (derived or derived_objects)
        and isinstance(obj, deps.native.MatrixBase)
        and metadata.get("derived_engine") == _engine_stamp(deps.native)
    ):
        # Only for the bytes they were computed from: a payload edited outside PyCauset (an
        # np.memmap in r+ mode) served the old determinant. One O(n^2) read (none more when
        # verified above), against the O(n^3) a saved determinant spares; files without a
        # checksum are not trusted.
        if checksum is None and saved is not None:
            checksum = format(int(deps.native._payload_checksum(obj)), "016x")
        if saved is not None and saved == checksum and metadata.get("derived_for") == _derived_for(metadata):
            if derived:
                deps.native._derived_cache_import(target, derived)
            # Sections: each part mapped and checked against its own checksum; an
            # entry with a part that does not match is dropped (recomputed when asked for).
            for entry in derived_objects or []:
                objs = [_open_section(desc, path, deps=deps) for desc in entry["parts"]]
                if all(o is not None for o in objs):
                    deps.native._derived_cache_import_objects(target, entry["key"], entry["signature"], objs)
        else:
            from .warnings import PyCausetStorageWarning, warn

            warn(f"{path}: the payload changed since it was saved, or its shape, dtype or view (or it "
                          "has no checksum); its saved derived values (determinant, norms, ...) are dropped and "
                          "will be recomputed",
                          PyCausetStorageWarning)

    return causet if causet is not None else obj


def _load_causet(obj: Any, metadata: dict, path: Path, *, deps: PersistenceDeps) -> Any:
    """The causal set a container holds: its bits (`obj`), its points (`obj`, representation
    "points"), or both (representation "points+bits": the points a section)."""
    import numpy as np

    from ..spacetime import MinkowskiDiamond

    st = metadata.get("spacetime", {})
    if st.get("type") != "MinkowskiDiamond":
        raise ValueError(f"unsupported spacetime in file: {st.get('type')!r}")
    spacetime = MinkowskiDiamond(int(st["args"]["dimension"]))
    representation = metadata.get("representation")
    if representation in ("points", "points+bits"):
        if representation == "points":
            points, bits = obj, None
        else:
            points, bits = _open_section(metadata["points"], path, deps=deps), obj
            if points is None:
                raise ValueError(f"invalid file: the points of {path} do not match their checksum")
        P = deps.native._EmbeddedPoints(spacetime._native_spacetime(), np.asarray(points))
        seed = int(metadata["seed"]) if metadata.get("seed_kept", False) else None
        c = deps.CausalSet._from_points(spacetime, P, seed, matrix=bits)
        _load_labels(c, metadata, path, deps=deps)
        return c
    # Written by save(), which only saves valid orders: no O(n^3) validation on load.
    embedded = bool(metadata.get("embedded", True))
    c = deps.CausalSet(n=int(metadata["n"]), spacetime=spacetime,
                       seed=int(metadata["seed"]) if embedded else None, matrix=obj, validate=False)
    if not embedded and metadata.get("seed_kept", False):
        c._seed, c._seed_kept = int(metadata["seed"]), True  # a random synthetic order's seed
        c._matrix = c._matrix._read_only_view()  # its source is the generator and the seed
    _load_labels(c, metadata, path, deps=deps)
    return c


def _load_labels(c: Any, metadata: dict, path: Path, *, deps: PersistenceDeps) -> None:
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
    labels = _open_section(metadata["labels"], path, deps=deps)
    if labels is None:
        raise ValueError(f"invalid file: the labels of {path} do not match their checksum")
    c._labels = np.array(np.asarray(labels), dtype=np.int64)
    c._labels.flags.writeable = False


def _save_blockmatrix(
    obj: Any,
    path: Path,
    *,
    deps: PersistenceDeps,
    BlockMatrix: Any,
    ThunkBlock: Any,
) -> None:
    from .submatrix_view import SubmatrixView


    # Generations: every save writes a fresh tree `<name>.blocks.<token>/`
    # and names it in the manifest; the parent container is replaced atomically, and only then
    # is the previous tree deleted. A crash at any point leaves the old snapshot whole (the old
    # parent still names the old tree). Children used to be committed into the live `.blocks/`
    # directory, and stale ones deleted, before the parent was replaced.
    def _safe_rmtree(p: Path) -> None:
        try:
            shutil.rmtree(p)
        except OSError:
            pass

    old_tree = None
    if path.exists():
        try:
            old_meta, _ = _read_new_container_metadata_and_offset(path)
            old_manifest = old_meta.get("block_manifest")
            if isinstance(old_manifest, dict):
                old_tree = _blocks_dir_of(path, old_manifest)
        except (OSError, ValueError):
            old_tree = None  # not a readable container: nothing of ours to delete
    tree_name = f"{path.name}.blocks.{uuid.uuid4().hex}"
    blocks_dir = path.parent / tree_name
    blocks_dir.mkdir(parents=True)

    try:
        children: list[list[dict[str, Any]]] = []
        for r in range(obj.block_rows):
            row_entries: list[dict[str, Any]] = []
            for c in range(obj.block_cols):
                blk = obj.get_block(r, c)

                # Evaluate thunks blockwise on save.
                if isinstance(blk, ThunkBlock):
                    blk = blk.materialize()

                # A cut tile is saved as the block layer computes it (`_leaf_operand`): the engine's
                # slice of its leaf (a window of a dense one, the tile of a structured or
                # complex_float16 one), the sub-grid of a nested grid (saved as a nested grid), a
                # slice of an evaluated thunk. It went through NumPy with a dtype table and an
                # element loop, and raised for nested grids and thunks.
                if isinstance(blk, SubmatrixView):
                    from .blockmatrix import _leaf_operand

                    blk = _leaf_operand(blk)

                child_name = f"block_r{r}_c{c}.pycauset"
                child_path = blocks_dir / child_name
                save(blk, child_path, deps=deps)  # a fresh directory: written in place

                # Pin child payload UUID for snapshot/integrity validation on load. The child
                # was just written by `save`: failing to read it back is an error, not a reason to
                # store the block without its integrity pin.
                child_meta, _ = _read_new_container_metadata_and_offset(child_path)
                child_uuid = child_meta.get("payload_uuid")
                if isinstance(child_uuid, str) and child_uuid:
                    row_entries.append({"path": child_name, "payload_uuid": child_uuid})
                else:
                    row_entries.append({"path": child_name})
            children.append(row_entries)
        _fsync_dir(blocks_dir)

        # BlockMatrix containers use an empty payload and store structure in metadata.
        meta: dict[str, Any] = {
            "rows": int(obj.rows()),
            "cols": int(obj.cols()),
            "seed": 0,
            "payload_uuid": uuid.uuid4().hex,
            "view": {"is_transposed": False, "is_conjugated": False, "scalar": 1.0},
            "payload_layout": {"kind": "none", "params": {}},
            "matrix_type": "BLOCK",
            "data_type": "MIXED",
            "block_manifest": {
                "version": 1,
                "blocks_dir": tree_name,
                "row_partitions": list(obj.row_partitions),
                "col_partitions": list(obj.col_partitions),
                "children": children,
            },
        }

        # Write file (single-file container) atomically via temp + replace.
        payload_offset = _HEADER_BYTES
        payload_length = 0
        tmp_path = _staging_file(path.parent, f".{path.name}.", ".part")  # a unique name per save

        with tmp_path.open("wb") as out_f:
            out_f.write(b"\x00" * _HEADER_BYTES)

            cur = out_f.tell()
            meta_offset = _align_up(cur, 16)
            if meta_offset != cur:
                out_f.write(b"\x00" * (meta_offset - cur))

            meta_payload = _encode_metadata_top_map(meta)
            block_payload_crc = _crc32(meta_payload)
            block_header = (
                _METADATA_BLOCK_MAGIC
                + struct.pack(
                    "<III",
                    _METADATA_BLOCK_VERSION,
                    _METADATA_ENCODING_VERSION,
                    0,
                )
                + struct.pack("<Q", len(meta_payload))
                + struct.pack("<I", block_payload_crc)
                + struct.pack("<I", 0)
            )
            if len(block_header) != 32:
                raise AssertionError("metadata block header size mismatch")
            out_f.write(block_header)
            out_f.write(meta_payload)
            meta_length = 32 + len(meta_payload)

            slot_a = _pack_slot(
                generation=1,
                payload_offset=payload_offset,
                payload_length=payload_length,
                metadata_offset=meta_offset,
                metadata_length=meta_length,
                hot_offset=0,
                hot_length=0,
            )
            slot_b = _pack_slot(
                generation=0,
                payload_offset=payload_offset,
                payload_length=payload_length,
                metadata_offset=meta_offset,
                metadata_length=meta_length,
                hot_offset=0,
                hot_length=0,
            )
            out_f.seek(0)
            out_f.write(_pack_preamble())
            out_f.seek(_SLOT_A_OFFSET)
            out_f.write(slot_a)
            out_f.seek(_SLOT_B_OFFSET)
            out_f.write(slot_b)
            out_f.flush()
            os.fsync(out_f.fileno())

        _replace(str(tmp_path), str(path))
        _fsync_dir(path.parent)
    except BaseException:
        _safe_rmtree(blocks_dir)  # the new tree is referenced by nothing: the old snapshot stands
        part = locals().get("tmp_path")
        if part is not None:
            Path(part).unlink(missing_ok=True)
        raise
    # The new snapshot is in place: the previous tree is garbage now.
    if old_tree is not None and old_tree != blocks_dir and old_tree.exists():
        _safe_rmtree(old_tree)


def _blocks_dir_of(path: Path, manifest: dict[str, Any]) -> Path:
    """The child tree a manifest names: `<name>.blocks.<token>` beside the file (a simple
    sibling name of that form only), or `<name>.blocks` for files written before generations."""
    name = manifest.get("blocks_dir")
    if name is None:
        return Path(str(path) + ".blocks")
    if (not isinstance(name, str) or name != Path(name).name or not name.startswith(f"{path.name}.blocks.")
            or any(ch in name for ch in "/\\:")):
        raise ValueError("invalid BLOCK file: blocks_dir must be a sibling '<name>.blocks.<token>' directory")
    return path.parent / name


def _load_blockmatrix(path: Path, metadata: dict[str, Any], *, deps: PersistenceDeps, BlockMatrix: Any,
                      verify: bool) -> Any:
    manifest = metadata.get("block_manifest")
    if not isinstance(manifest, dict):
        raise ValueError("invalid BLOCK file: missing block_manifest")

    row_parts = manifest.get("row_partitions")
    col_parts = manifest.get("col_partitions")
    children = manifest.get("children")
    if not (isinstance(row_parts, list) and isinstance(col_parts, list) and isinstance(children, list)):
        raise ValueError("invalid BLOCK file: malformed manifest")

    blocks_dir = _blocks_dir_of(path, manifest)
    if not blocks_dir.exists():
        raise FileNotFoundError(f"missing blocks directory: {blocks_dir}")

    grid: list[list[Any]] = []
    for row in children:
        if not isinstance(row, list):
            raise ValueError("invalid BLOCK file: children grid must be list-of-lists")
        out_row: list[Any] = []
        for entry in row:
            if not isinstance(entry, dict) or "path" not in entry:
                raise ValueError("invalid BLOCK file: child entry must be a dict with path")
            rel = entry["path"]
            if not isinstance(rel, str) or not rel:
                raise ValueError("invalid BLOCK file: child path must be a non-empty string")
            # Disallow path traversal / absolute references. Child references are filenames
            # within the sibling blocks directory.
            if rel != Path(rel).name or "/" in rel or "\\" in rel or ":" in rel or rel in {".", ".."}:
                raise ValueError("invalid BLOCK file: child path must be a simple filename")
            child_path = blocks_dir / rel

            expected_uuid = entry.get("payload_uuid")
            if expected_uuid is not None:
                if not isinstance(expected_uuid, str) or not expected_uuid:
                    raise ValueError("invalid BLOCK file: child payload_uuid must be a non-empty string")
                try:
                    child_meta, _ = _read_new_container_metadata_and_offset(child_path)
                    actual_uuid = child_meta.get("payload_uuid")
                except Exception as e:
                    raise ValueError("invalid BLOCK file: failed to read child metadata") from e
                if actual_uuid != expected_uuid:
                    raise ValueError("invalid BLOCK file: child payload_uuid mismatch (snapshot violated)")

            out_row.append(load(child_path, deps=deps, verify=verify))
        grid.append(out_row)

    obj = BlockMatrix(grid)
    if list(obj.row_partitions) != list(row_parts) or list(obj.col_partitions) != list(col_parts):
        raise ValueError("invalid BLOCK file: partitions do not match child block shapes")
    return obj
