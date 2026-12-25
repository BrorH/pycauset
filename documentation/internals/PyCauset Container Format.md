# PyCauset Container Format

Box in the engine map: persistence ([[internals/Architecture|Architecture]], section 5.6; [[internals/engine-map/Python package|Python package]]).

This page specifies the on-disk container format for `.pycauset` files.

If you want a conceptual and user-oriented explanation (how to save/load safely, copying rules, mental model), start here:

- [[guides/Storage and Memory]]

## Goals

The container format is designed to satisfy three constraints at once:

1) **mmap-friendly payload**: large payload bytes live at a stable, aligned offset.
2) **deterministic load**: loading selects an active header slot in $O(1)$.
3) **crash-consistent saves**: every save writes a whole new file and renames it over the target (below). Both CRC-checked header slots are written (a damaged one has a backup); they also leave room for append-only metadata updates committed by flipping a slot, which no code makes.

## High-level layout

1) Fixed **4096-byte header** with a preamble + two header slots (A/B).
2) **Payload region** at `payload_offset` (aligned to 4096 bytes).
3) **Metadata block** at `metadata_offset` (aligned to 16 bytes), after the payload and any
   derived-value sections (below).

## Endianness

- Containers are **little-endian only**.
- A header endian marker allows fast failure on unsupported endianness.

## Alignment

- `payload_offset` is aligned to **4096 bytes**.
- `metadata_offset` is aligned to **16 bytes**.

## Fixed header (4096 bytes)

The file begins with a fixed header region:

- A 16-byte preamble.
- Two 128-byte header slots (A and B).
- The remainder reserved (zero in the current format).

### Preamble (offset 0)

| Field | Type | Notes |
|---|---:|---|
| `magic` | 8 bytes | ASCII `PYCAUSET` |
| `format_version` | u32 | 4 (`_FORMAT_VERSION`, `container.py`); any other revision is refused (below) |
| `endian` | u8 | 1 = little-endian |
| `header_bytes` | u16 | current = 4096 |
| `reserved0` | u8[1] | must be 0 |

### Header slots (A and B)

Each slot is 128 bytes and stores the authoritative pointers.

| Field | Type | Notes |
|---|---:|---|
| `generation` | u64 | monotonic; higher wins |
| `payload_offset` | u64 | aligned to 4096 |
| `payload_length` | u64 | bytes |
| `metadata_offset` | u64 | aligned to 16 |
| `metadata_length` | u64 | bytes |
| `hot_offset` | u64 | 0 |
| `hot_length` | u64 | 0 |
| `slot_crc32` | u32 | CRC32 of the first 7 fields (56 bytes) |
| `slot_reserved` | u8[68] | must be 0 |

Slot validity:

- `slot_crc32` matches
- offsets/lengths are in-range for file size
- alignment constraints satisfied

Active slot selection:

- Choose the valid slot with the highest `generation` (equal generations, which a correct writer never produces: slot B). One reader implements this (`persistence._read_active_slot_and_typed_metadata`).
- If neither slot is valid, loading fails.

## Payload region

The payload is raw bytes suitable for memory mapping:

- Starts at `payload_offset`.
- Spans `payload_length` bytes.
- Interpretation is defined by the metadata: `structure`, `dtype`, `rows` / `cols`, and
  `has_diagonal` for triangles (the packed layout depends on it).

## Metadata block

Metadata is one block after the payload. The active header slot points to it.

### Metadata framing (at `metadata_offset`)

| Field | Type | Notes |
|---|---:|---|
| `block_magic` | 4 bytes | ASCII `PCMB` |
| `block_version` | u32 | v1 = 1 |
| `encoding_version` | u32 | typed-metadata encoding version; v1 = 1 |
| `reserved0` | u32 | must be 0 |
| `payload_length` | u64 | bytes of encoded metadata payload |
| `payload_crc32` | u32 | CRC32 of encoded metadata payload |
| `reserved1` | u32 | must be 0 |
| `payload` | bytes | length = `payload_length` |

If framing or CRC fails, loading fails deterministically.

### Typed metadata map

The encoded metadata payload is a single top-level map with string keys.

Reserved namespaces:

- identity: `rows`, `cols`, `structure` (`dense`, `triangular`, `symmetric`, ...), `dtype`
  (NumPy's name: `float64`, `complex64`, `bool`, ...; revision 4 since the complex names changed),
  `has_diagonal` (triangles), `seed`, `payload_uuid`, `payload_layout` (written, not checked
  on load)
- `payload_checksum`: 16 hex digits, a 64-bit hash of the payload bytes (four multiply-rotate
  lanes; `_payload_checksum` in `bind_persistence.cpp`), written by every save. Not a CRC of the
  file: it covers exactly the `payload_length` bytes at `payload_offset`.
- the saved view state, at the top level as in a section's description: `scalar` (`{real, imag}`),
  `is_transposed`, `is_conjugated`; `has_diagonal` for a triangle; `bit_view` for a lazy view
  over a causal matrix's bits (the payload is the bits: the view's class, dtype, sign, cells,
  factor and flags). One record writes and reads all of them (`_internal/stored.py`)
- provenance (revision 2, every file): `writer` (`pycauset` version, `git` commit in a source
  checkout, `platform`, `machine`, `python`, `numpy`, `blas`, `sampler`: the shared sampler version,
  `_SAMPLER_VERSION` in `spacetime.py`; one record with the benchmark database's, `_internal/provenance.py`),
  `created` (UTC, ISO 8601 to the second) and `attrs` (the user's `save(..., attrs=)`: a map;
  a complex number as `{"__complex__": [re, im]}`). `pc.info` reads them with the header alone.
- causal sets: `object_type` (`"CausalSet"`), `n`, `spacetime` (`type` and `args`), `seed`,
  `seed_kept` (the seed still describes the set: a sprinkle's, or a random synthetic order's
  generator's; false after its points were moved) and, for a sprinkle, `representation`
  (`"points"`: the payload is the n x d points; `"points+bits"`: the payload is the bits and the
  points a section), and for a sprinkle whose seed is kept, `sampler` (the sampler version that
  drew the points from the seed, `_SAMPLER_VERSION` in `spacetime.py`; a file without it is
  version 1). A set made by `CausalSet.restrict` keeps its `density`. Labels: `label_names` (a
  list, for names such as a poset string's) or `labels` (a section descriptor: an int64 section
  after the payload and the points). A seed from another version loads as the points without the seed (`c.seed` is
  `None`), with a `PyCausetStorageWarning`. A set without `representation` was built from a
  matrix: no coordinates
- block matrices: `matrix_type` (`"BLOCK"`: load branches on it; the identity keys are then the
  grid's `rows`, `cols` and `dtype`, with no `structure`) and `block` (`row_partitions`, `col_partitions`, `dtype`, and `leaves`: a grid of
  section descriptors, a nested grid as a nested `block`); each leaf is a section of the file
- `derived`: computed values of the payload (determinant, slogdet, trace, sum, norms, rank),
  a list of `[key, kind, values...]` entries; the key names the quantity, its parameters, the
  dtype, structure and view it was computed for (`include/pycauset/math/DerivedCache.hpp`).
  `kind` is `complex`, `slogdet`, `real`, `int` or `reduction` (an integer sum carries its
  128-bit value as decimal text). `derived_engine` names the build that computed them; load
  imports them only into the same build, and only when the loaded payload hashes to
  `payload_checksum`, so a payload changed by another program drops them (with a
  `PyCausetStorageWarning`, under `verify=False`; verified, load raises first).
- `derived_objects`: object-valued derived values (eigenvalue vectors, the inverse,
  eigenvectors, factorizations, a causal set's links), stored as sections after the payload, each at a 64-byte-aligned
  offset: a list of `{key, signature, parts}`, each part describing one stored object
  (`offset`, `length`, `checksum`, `structure`, `dtype`, `rows`, `cols`, `seed`,
  `is_transposed`, `is_conjugated`, `scalar`, `has_diagonal` for triangles). Signature `E` is
  a relation held as lists (the links, key `links`): two parts, `ptr` (uint64, rows + 1
  offsets) and `cols` (uint32, the columns row after row, at least one entry), the edges
  relation's CSR lists (order/Edges.hpp), about 12 bytes a link where its bits take n / 16 bytes
  a row. Load maps a section
  copy-on-write and keeps it only if its length and checksum match. `derived_for` records the
  shape, dtype, structure and view the derived values were computed for; load imports `derived`
  and `derived_objects` only when it matches the file's (with `derived_engine` and
  `payload_checksum` as above).

Readers ignore unknown keys.

**When the revision goes up.** A key a reader may ignore with the file still loading right (an
optional record: provenance, `derived`, `attrs`) is added without a bump, and listed above. Any
change an older reader would load *wrong* by ignoring it bumps `_FORMAT_VERSION`: a new structure
or payload kind, a new required key, a key whose absence changes the meaning (as `sampler`), or a
new meaning for an existing key. Every key the writer writes is listed here: a new key is checked
against this list for a collision before it is added.

## How a file is written

Every save writes a whole new file: a uniquely named hidden sibling
(`.<name>.<host>-<pid>.<random>.part`, created with mode 0666 less the umask, or the replaced
file's mode and group) with the header, payload, metadata block and both slots (identical but for the generation,
so a damaged slot has a CRC-checked backup), fsynced, then renamed over the target and the
directory fsynced. The engine writes the payload at `payload_offset` first (derived-value
sections after it), each through the shared writer (`io::Stored` on that section of the staging
file, opened as plain bytes: explicit write-through stripes once it is at least the explicit
routes' minimum, never dirty mapped pages; Out of Core.md, "Explicit writes"), then Python writes the metadata block and the 4096-byte header, one write
each; the file system reads the gaps as zeros. A save through a symbolic link replaces the
file it points to. The path is not resolved otherwise (a relative one is taken against the
current directory, as `open` takes it), except one with `..`, which is resolved first so the
staging file and the target share a directory. Missing directories are created when the staging
file cannot be (not looked for on every save). An object loaded from the old file keeps
reading its mapping of it. No code appends metadata to an existing file or flips slots in place; the two-slot header
leaves room for that (an O(1) metadata update) if it is ever needed.

One other writer exists: the causal set builder page (`python/pycauset/_web/builder.html`,
`PycausetFile`) writes two kinds of these files in JavaScript, since on the documentation site
it has no engine: a causal matrix (strict triangular `bool`) and a causal set (that matrix, or
its 2D points, with a labels section). `tests/engine/test_build.py` compares its files with
`pc.save`'s (payload, sections, metadata) and loads them with `verify=True`, so a change to
this format, the triangular bit layout or the checksum fails there until the page follows.

Save computes `payload_checksum` from the object's storage right after writing it (one more
read of the payload, from RAM or the page cache). A write into the object by another thread
during the save can make the file differ from it; load then reports the mismatch.

Load: pick the valid slot with the highest generation, check its pointers and CRCs, read the
metadata, map the payload at `payload_offset` copy-on-write, then (with `verify=True`; the
default is `verify=False`) read the payload once and compare its hash with `payload_checksum`: a mismatch, or a file
without one, raises `ValueError` (one flipped bit of a causal matrix loaded as another order,
silently, when only the header and metadata had CRCs). Identity matrices have
no payload and nothing to verify. `verify=False` skips the read: the load is O(1), for a file
larger than RAM (a causal matrix of 10^6 elements is 62.5 GB) of which only a part will be
read. Under `verify=False` a file that carries derived values (a saved determinant, norms,
...; metadata keys `derived`, `derived_objects`, written by this engine build) still has its
payload read once to compare with `payload_checksum`, and the values are taken over only if
they match (a payload edited outside PyCauset would otherwise serve the old determinant); on a
mismatch they are dropped with a `PyCausetStorageWarning`.

## Debugging notes

### When a `.pycauset` file fails to load

1) Confirm magic `PYCAUSET` and version.
2) Inspect header slot A/B:
	- CRC valid?
	- offsets/lengths in-range?
	- alignments satisfied?
	- which slot is active?
3) Validate the metadata block framing and CRC.
4) Compare the payload's hash with `payload_checksum` (`pc.load(path, verify=False)` opens a
   file that fails only this check, to inspect it).

`load` checks all of this in one reader (`container._read_active_slot_and_typed_metadata`)
and raises `ValueError` naming the first check that failed (`invalid file: ...`,
`<path>: this file has format revision N, written by an older PyCauset; ...`, with what to do); the message is the diagnosis.

Golden files: `tests/files/format<N>/` holds one file of each kind written by the build that
introduced revision N (`tests/files/make_fixtures.py`, run once per revision, never rewritten);
`tests/engine/test_file_fixtures.py` loads every revision's files in every build. A change to
the format bumps `_FORMAT_VERSION` (container.py), replaces the old revision's folder with the new
one, and deletes the reading code of the old revision: one revision is read (pre-alpha, no user
data to carry over). The causal set
builder (`python/pycauset/_web/builder.html`, opened by `pc.build` and served by the docs site)
has its own JavaScript reader and writer of the format and changes with it:
`tests/engine/test_build.py` sends files both ways between the page and the engine in a headless
browser (CI's Linux job installs Playwright for it).

