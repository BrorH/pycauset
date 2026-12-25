# Storage Semantics

Box in the engine map: persistence and storage ([[internals/Architecture|Architecture]], sections 5.2 and 5.6; [[internals/engine-map/Memory and IO|Memory and I/O]]).

This page is the developer-facing hub for how storage works. User-facing guidance lives in [[guides/Storage and Memory]], but the mechanics and invariants are captured here.

## Canonical references
- [[guides/Storage and Memory]] (user workflow + container overview)
- [[internals/PyCauset Container Format|PyCauset Container Format]] (the container specification)

## Release 1 guarantees (storage)
- Single-file `.pycauset` container, little-endian, with a 4096-byte header holding two slots (A/B). The valid slot with the highest generation is active; CRC mismatch or out-of-range pointers fail deterministically.
- Payload offset is 4096 and metadata offset 16-aligned. Each save writes a whole new file and
  renames it over the target; nothing is updated in place.
- Typed metadata is a single map (keys in [[internals/PyCauset Container Format|Container Format]]).
- Block matrices persist in one container: each leaf a section of it, the grid (partitions,
  dtype, leaf descriptors) in the metadata under `block`.

## Snapshot + mutation semantics
- `.pycauset` files are immutable snapshots; `load()` returns a snapshot-backed object: the
  payload is mapped copy-on-write (MAP_PRIVATE / FILE_MAP_COPY), so a write makes that page
  private and never reaches the file (F-093).
- Saving writes a uniquely named hidden sibling (`.<name>.<host>-<pid>.<random>.part`: a new
  file's permissions, or the replaced file's mode and group), fsyncs it, renames it
  over the target (atomic) and fsyncs the directory: an object loaded from the target keeps
  reading its mapping of the old file, and a crash leaves either the old or the new file.
  On Windows too: where `os.replace` refuses a mapped target, `_internal/fs.py` renames with
  POSIX semantics (the name moves to the new file, the mapped old file lives on unnamed until
  its last mapping closes; Windows 10 1709+, NTFS).
- A killed save (kill -9, an OOM kill, a time limit) leaves its staging file. The first save
  into a directory in a process deletes the staging files there that this machine's dead
  processes wrote before the process started (`persistence._sweep`); another machine's, or a
  live process's, are left alone.
- Header `hot_offset` / `hot_length` are 0.
- Block matrices are one file like any other, so the same rename commits them.

Load picks the highest-generation valid slot, validates pointers and CRCs, reads the metadata and
maps the payload at `payload_offset`. With `verify=True` it also reads the payload once and
checks it against the saved checksum; by default (`verify=False`) it skips that read, except for a file that
carries derived values, whose payload is always checked before they are trusted
([[internals/PyCauset Container Format]]).

## Debugging checklist
- Confirm magic/version/endian in the preamble (`PYCAUSET`, format revision 4 (the only one read), little-endian).
- Validate header slots: CRC, pointer ranges, alignment (payload 4096-aligned, metadata 16-aligned), choose highest valid generation.
- Validate metadata framing: `PCMB`, versions supported, payload length within file, CRC32 matches.
- Validate payload pointer: `payload_offset + payload_length` within file; payload is mmap-friendly at that offset.

## See also
- [[guides/Storage and Memory]]
- [[internals/Memory and Data.md|Memory and Data]]
- [[project/protocols/Documentation Protocol.md|Documentation Protocol]]
