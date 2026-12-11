# Core

This section describes behaviors that apply to PyCauset's storage-backed objects.

User-facing base types:

- [[docs/classes/matrix/pycauset.MatrixBase.md|pycauset.MatrixBase]]
- [[docs/classes/vector/pycauset.VectorBase.md|pycauset.VectorBase]]

Streaming access hints:

- [[docs/classes/core/pycauset.AccessPattern.md|pycauset.AccessPattern]]
- [[docs/classes/core/pycauset.MemoryHint.md|pycauset.MemoryHint]]

Errors and warnings:

- [[docs/classes/core/pycauset.StaleThunkError.md|pycauset.StaleThunkError]]: a lazy block
  result read after an input was written
- [[docs/classes/core/pycauset.PyCausetWarning.md|pycauset.PyCausetWarning]]: the warnings
  PyCauset issues, and how to filter them

## Storage

Matrices and vectors are backed by RAM or by a memory-mapped file; the API is the same either
way. Any of them can be saved as a `.pycauset` snapshot
([[docs/functions/pycauset.save.md|pycauset.save]],
[[docs/functions/pycauset.load.md|pycauset.load]]). The file stores the shape, dtype, structure
and view state (a transpose, a conjugation, a scalar factor) with the payload. A loaded snapshot
is not written back: writing into a loaded object does not change the file.

For persistence and snapshots, see:

- [[guides/Storage and Memory.md|Storage and Memory]]
