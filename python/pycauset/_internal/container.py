"""The `.pycauset` container format: the header with its two slots, the metadata block and its
encoding, and reading them back (documentation/internals/PyCauset Container Format.md). Saving
and loading objects is persistence.py."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

from .fs import open_for_read as _open_for_read

_MAGIC = b"PYCAUSET"  # 8 bytes
# The file format's revision. 2 (R2): block matrices as one grid of sections (#133), the writer
# record (`writer`, `created`) and user `attrs`. Revision 1 files (0.8) load, except block
# matrices, whose layout changed (a clear error instead of "invalid file").
# 3: a lazy view over a causal matrix's bits saved as its bits and a `bit_view` record. Only such
# files carry it: a reader of 1-2 would load the bits alone, as a causal matrix, without an error.
_FORMAT_VERSION = 2
_BIT_VIEW_VERSION = 3
_READABLE_VERSIONS = (1, 2, 3)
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


def _revision_for(meta: Any) -> int:
    """The oldest revision that reads `meta` as written: the one a reader must know (a block
    matrix's leaves are records inside its grid)."""
    def has_bit_view(v: Any) -> bool:
        if isinstance(v, dict):
            return "bit_view" in v or any(has_bit_view(x) for x in v.values())
        return isinstance(v, list) and any(has_bit_view(x) for x in v)

    return _BIT_VIEW_VERSION if has_bit_view(meta) else _FORMAT_VERSION


def _pack_preamble(version: int = _FORMAT_VERSION) -> bytes:
    # 16 bytes total: 8 + 4 + 1 + 2 + 1
    return struct.pack(
        "<8sIBHB",
        _MAGIC,
        version,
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
        if version not in _READABLE_VERSIONS:
            raise ValueError(f"this file has format revision {version}, written by a newer PyCauset; this one reads "
                             f"revisions {_READABLE_VERSIONS[0]}-{_READABLE_VERSIONS[-1]}: upgrade PyCauset to load it")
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
    active = dict(active, format=version)
    return active, active_name, typed_meta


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


def _container_header(payload_offset: int, payload_length: int, meta_offset: int, meta_length: int,
                      meta: dict[str, Any] | None = None) -> bytes:
    """The container's first _HEADER_BYTES: the preamble (with `meta`'s revision), slot A
    (generation 1) and slot B (generation 0, the CRC-checked backup), zeros after."""
    slots = [
        _pack_slot(generation=g, payload_offset=payload_offset, payload_length=payload_length,
                   metadata_offset=meta_offset, metadata_length=meta_length, hot_offset=0, hot_length=0)
        for g in (1, 0)
    ]
    head = _pack_preamble(_revision_for(meta)) + slots[0] + slots[1]
    if len(head) != _SLOT_B_OFFSET + _SLOT_SIZE:
        raise AssertionError("container header layout mismatch")
    return head + b"\x00" * (_HEADER_BYTES - len(head))
