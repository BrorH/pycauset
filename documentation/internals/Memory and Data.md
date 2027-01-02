# Memory & Data Architecture

Box in the engine map: [[internals/engine-map/Memory and IO|Memory and I/O]] and [[internals/engine-map/Objects, lazy and derived values|Objects, lazy and derived values]] ([[internals/Architecture|Architecture]], sections 5.2 and 5.7).

How PyCauset stores matrices and vectors, and how it decides whether a given
object lives in RAM or on disk.

## Tiered storage

PyCauset can handle matrices larger than RAM. It does that by keeping each object
in one of two places:

- **RAM**: through the RAM buffer pool (below): blocks of 128 KiB and more are the system's
  pages (`mmap`, `VirtualAlloc`; zero when fresh), smaller ones the C heap's. The fast path. On Linux, blocks of
  32 MiB and more (a fresh mapping on every allocation) are marked `MADV_HUGEPAGE`, as NumPy
  marks its arrays, so filling them faults per 2 MiB page instead of per 4 KiB.
- **Disk**: a memory-mapped file, either a temporary session file (`.pycauset-tmp`) or a
  persisted `.pycauset` snapshot.

Each object is placed once, at creation: in RAM when it fits the memory budget, otherwise in
a file (or when you ask, `storage="disk"` or `max_in_ram_bytes`). It
is never moved later: kernels hold raw pointers into their operands (F-120).

## PersistentObject

Every matrix and vector inherits from `PersistentObject`. It holds a shared
`MemoryMapper` (the storage: heap memory or a mapped file; views and copy-on-write
siblings share one) and the view metadata.

- On creation it decides RAM vs file (below) and creates the storage.
- The storage goes with its last owner: the mapper's destructor frees the memory or
  unmaps the file, and deletes the file if it is temporary (auto-named, a copy, or an
  explicit `.pycauset-tmp` name). A file the user named and a loaded snapshot are never deleted.
- On POSIX a mapped file keeps no open file descriptor (the mapping keeps the file
  alive), so the number of file-backed objects is not limited by the fd limit. A temporary
  file's name is removed as soon as it is mapped (`set_temporary`; nothing reopens it by name),
  so a killed process leaves nothing behind ; `MemoryMapper::live_temporary_files`
  (`_live_temp_files`) lists the live ones. Windows marks a temporary delete pending (the
  classic disposition, `FileDispositionInfo`) on a DELETE handle reopened from the file's, right
  after `CreateFileW` for a new `.pycauset-tmp` file (`mark_delete_pending` in `open_file`:
  sizing, mapping and the explicit read and write handles, reopened from its handle, work on it;
  Windows refuses the disposition once a file is mapped). The name stays listed until the last
  handle closes (no one can open it by name meanwhile), and
  the system deletes the file then, however the process ends, dropping its written pages
  unwritten. A POSIX-semantics delete (`FILE_DISPOSITION_FLAG_POSIX_SEMANTICS`), used before,
  removed the name at once but made the close write every modified page to the deleted file
  first (windows-latest: a written 6 GiB temporary 24 s to close, 0.36 s now;
  `FILE_ATTRIBUTE_TEMPORARY`, truncating first, `MEM_RESET` and `DiscardVirtualMemory` did not
  help). Where marking fails (a read-only directory) the destructor deletes the file, and the
  sweep at import and at exit deletes a dead process's files (the pid in the name, checked on
  Windows too: the engine's files share delete). Closing a large mapping still takes a while
  (Windows unmapping, Linux's munmap of a deleted file's page cache), so a temporary of 64 MB or
  more is closed on a thread of its own (`Closer` in MemoryMapper.cpp, at most 4 waiting, else
  the caller closes its own): `del` returns at once, and a new file short of disk space waits for those closes first.

### The plan at the entry

`core/MemoryPlan.hpp` (design: `documentation/dev/design/MEMORY_PLAN.md` §3.2): an operation's
entry declares its cost as data (`Cost`: the result's size and its routes; a `Route`: working
memory, minimum and wanted, the storage it writes out for itself, its passes over the operands)
and makes a `Plan` on the calling thread before its first allocation. The plan picks the route
(the first, the RAM route, while it and the result fit the budget's room; otherwise the fewest
passes among the routes whose minimum fits), claims its working memory from the budget
(`core/MemoryBudget.hpp`) for the call, or refuses with the numbers (`storage_error`:
MemoryError) before anything is written. Every refusal for RAM is one text, `budget::refuse`: what
the call needs, the room it had, and what bounded the room (the machine's free memory less the
reserve, or `set_memory_limit` less what PyCauset holds) with both figures; the plan, a claim and
the export guard raise it, nothing else writes its own. Before any of them refuses, `budget::give_back` hands back what PyCauset holds by choice: closing temporaries, the pool's free buffers, and its own mapped file pages (every write-behind view written and released, clean private ones paged out), then the room is read again. A governing plan also decides by the room as it would be with what
is held by choice given back (`budget::room_giving_back_held`: the write-behind's resident parts
and the closing temporaries), and gives them back when its pick needs more than `room()`. On Windows
a newly mapped file gets a resident part of three quarters of the room for held memory, which is owed
while its pages are not in memory: an inverse of a loaded 23 GB file on a 32 GB PC was planned in
5.3 GB of 21.3 before. Every family entry plans (`entry_plan`), and so do the products, the matrix-vector entries
(math/MatVec.cpp), the slab routes and the LAPACK entries (`cpu::lapack_cost`: for the dense factorizations, the kernel's own buffers plus the workspace LAPACK's own query asks for, `blas::*_workspace`, and OpenBLAS's working buffers; measured copies only for solve, lstsq and the matrix functions); the routines without a
plan are listed in [[internals/Architecture|the engine map]], "Known gaps". A RAM route whose result goes to a
file of 64 MB or more (a smaller one is written through its mapping) also holds the file writer's least stripes (`RangeWriter::least_held`, one per worker and the
queue's two) beside what it still holds while it writes (`Route::work_writing`; unset: its whole
work): the plan checks both before it picks the route. The peak a plan reports has the stripes
the writer takes with room for them (`RangeWriter::most_held`: one per worker, a queue of 32 and 4 being
written, claimed by the writer itself), for any result that goes to a file.

While a plan lives, every storage created on its thread (`PersistentObject` construction, RAM or
file) is charged to the outermost plan: drawn from its claim first (then placed in RAM; a storage the
plan makes itself, `Plan::make`, where its decision put it), and refused past the larger of what it declared (result and
temporaries) and the room at the plan. Set after a route wrote a causal matrix out as dense int64
inside `(2 * C) @ x` and a 200,000-element run filled a 32 GB machine's memory and disk. A nested
plan draws from its caller's claim where that covers it; realizing a lazy result (the user's
object) is outside the call (`Plan::Outside`). `pc.set_memory_limit(1)` (no room) lets tests see a
refusal at small sizes. `pc.last_io_trace(op)["plan"]` records the route, the claim, the declared
result size and passes.

### Snapshot immutability

A persisted `.pycauset` file behaves like an immutable snapshot once loaded:

- Loading it gives you a snapshot-backed view.
- Mutating it does not overwrite the snapshot file. A write goes to the file's copy-on-write
  pages while the pages it writes fit the memory budget: a write costs what it writes
  (`PersistentObject::ensure_unique(runs)`, `MemoryMapper::admit_private_write`, which keeps
  a bit per written page). Past the budget it first copies the storage into a temporary file
  of its own, which the write-behind writes back. The written pages are private
  memory nothing releases: Linux maps the file `MAP_NORESERVE` and takes a page as it is first
  written. Windows charges the whole view to the commit limit when it becomes writable
  (`FILE_MAP_COPY`), and counts it as the process's private memory from then on, so there the
  first write still needs room for the whole file (charging a page at a time there needs a view
  per written range: not done). Writers tell the gate their byte runs (a scatter its lines, `set` its
  element); one that does not is charged the whole storage.

See [[guides/Storage and Memory]] for the user-facing policy.

## The Memory Governor

`MemoryGovernor` is the singleton that decides what fits in RAM.

- **Budget.** It polls the OS for two figures, each with one meaning on every system. The
  **available** memory is the physical memory free for more pages, PyCauset's own resident file
  pages outside it (`GlobalMemoryStatusEx`'s available physical memory on Windows, whose
  available list never holds a working set; `MemAvailable` on Linux less the process's resident
  file pages, statm's shared pages, which it counts as reclaimable; `free + inactive` pages on
  macOS). The **commit room** is the memory free for more private allocations: on Windows also
  the commit limit less the commit charge (private memory past it makes Windows grow the page
  file and page the machine), the available figure elsewhere. PyCauset's objects and working
  memory are placed by the commit room (`budget::room`, `fits`, `Claim`); file pages charge no
  commit (a loaded file's only once written), so the pressure level, the write-behind and the
  resident parts (`room_for_files`, `room_for_held`, `keep_resident`) go by the available figure.
  It keeps a safety margin, the **memory
  reserve** (10% of RAM or 2 GB, whichever is smaller; `pycauset.set_memory_reserve`). On
  Linux the cgroup limit of the process counts as well (`read_cgroup_memory`: the tightest
  limit over the process's cgroup and the ones above it, v2 or v1; the room is the limit
  minus the working set: the clean file cache, active or inactive, counts as room, the process's
  own resident file pages do not, as on the host; bug 688), so a
  container or batch job is budgeted by its own limit, not the host's RAM.
- **Pressure.** `read_pressure()` (at most every 50 ms) gives the OS's own measure, none /
  rising / high, with PyCauset's private memory and the machine's unwritten data (Out of Core.md,
  "Keeping the machine responsive"); the write-behind and placement use it.
- **Placement.** A new object (or a copy-on-write copy) goes to RAM when
  `core::Plan::place(size)` says so (`core/MemoryPlan.hpp`: the operation's plan, carried into
  the pool's workers, then `budget::place_in_ram`'s rule in `core/MemoryBudget.hpp`), otherwise to an auto-named
  temporary file in the backing directory. The rule, in order: the calling thread's placement
  request (below); below 1 MiB, RAM always (a file would free next to nothing and cost its
  creation and removal); otherwise the size must fit the budget's `room()`: the available
  figure less the reserve, less the working memory running calls have claimed, and, when a
  memory limit is set (`pycauset.set_memory_limit`, `PYCAUSET_MEMORY_LIMIT`), at most the
  limit less the process's private memory less those claims, each claim counted past what the
  running calls have taken from the pool since they began (taken, it is in the private memory
  already: counted twice, a call's files had no room and the write-behind dropped its operand's
  pages at every pass). While the pressure is rising
  twice the reserve is kept free; while it is high only objects up to 64 MB go to RAM. There
  is no registry: the OS's figure already counts PyCauset's own memory. Nothing already
  allocated is spilled: a running kernel holds raw pointers into its operands, and spilling
  one under it crashed (F-120).

The placement request is per thread (`budget::set_thread_request(ram_up_to)`: a new storage
of more than `ram_up_to` bytes goes to a file, 0 sends every one, -1 is none and the default;
it returns the previous request). `storage="disk"` and `max_in_ram_bytes` set it for one call
through Python's `matrix_api.files_above(bytes)` (native `_native._set_thread_placement`),
without touching other threads; an operation's worker thread takes on its caller's request
(`run_step_watched`, `LongRun.cpp`).

## The RAM buffer pool

RAM storage comes from a bounded, process-wide pool of freed blocks (`core/BufferPool.hpp`,
state in `BufferPool.cpp`), not straight from the C heap: a fresh block costs a page fault
per 4 KiB on its first write, about as much as the arithmetic of an 8 MB result, and the C
library returns large freed blocks to the system (glibc always from 32 MiB; the Windows heap
from 128 KiB). `MemoryMapper` takes a block with `pool_acquire(bytes, zero)` and gives it
back with `pool_release`; the pool keeps freed blocks of at least 128 KiB and at most half
its limit, their sizes rounded up to 64 KiB, hands the next request the most recent one of its
size, else the smallest that covers it at most twice over, else the largest that can grow to it
from at least half (a block of 4 MiB and more reserves twice its size of address space and commits what it is
used for; reused pages are cleared only when zeroed storage is asked for), and drops the oldest first
beyond its limit (256 MiB by default; `pycauset.set_memory_pool`, 0 turns it off) or beyond
the memory budget's room above a 128 MiB floor (two out-of-core panels: the I/O stripes and tile buffers of passes past the memory, where the room is near 0) (`budget::room()`, which already counts what the pool holds: so at most
half of what PyCauset may still take, given back as the room shrinks; under a 300 MB
`set_memory_limit` a fixed 256 MiB pool had held most of it). The pooled sizes are the
system's pages, mapped per block and unmapped when the pool lets one go, never the C heap's:
glibc's heaps kept freed large blocks once its mmap threshold had grown to the largest block
freed (an hour-long researcher session: 10 MB live, 280 MB freed but kept in the worker
threads' heaps, the process creeping by ~135 MB; bug 690). File
storage is not pooled. Kernels take their per-tile scratch buffers from the same pool
(`core::PoolScratch<T>`): one tile of rows read out of a structured operand, allocated,
written and freed per tile, cost 33-200 us on the Windows heap. A call's scratch comes out of what its plan
was granted for it; where the room is short, a loop runs fewer parts side by side.

### Execution on mapped storage

Kernels run directly on the storage, RAM or mapped file (BLAS on the mapped pages; the OS
pager does the I/O). Past the memory the routines of [[internals/Out of Core|Out of Core]] read by panels
and tiles instead (the panel product, the tiled GEMM).

## IO Accelerator

`IOAccelerator` makes the disk-backed path fast by telling the OS what is coming.

- **Create:** a new file is sized once and reads as zeros. Its blocks are reserved, never a
  sparse size: a sparse file larger than the disk's free space died with SIGBUS at the first write
  past it. Every platform checks the free space first (`fstatvfs`; Windows
  `GetDiskFreeSpaceEx`): `fallocate` of more than the disk holds reserved every free block before
  it failed, so other writers to that disk saw it full for a moment. The check keeps the **disk
  reserve** free as well: 5% of the disk, at most 10 GiB, for the operating system and other
  programs (a full system disk stops the whole machine: the page file cannot grow). Saves
  check the same reserve before their first byte (`pycauset::require_disk_room`: `pc.save`'s
  payloads, `save_npy`, `save_npz`). Linux then uses
  `fallocate` (`ftruncate` only where the file system has none); macOS `ftruncate`; Windows
  `SetEndOfFile`. No room is `pycauset::storage_error` (`MemoryError`
  in Python), and the file is removed. (Windows' `SetFileValidData` is not used: it skips the
  zeroing and exposed stale disk contents.) A new file that fits in RAM is
  pre-faulted (`MAP_POPULATE` / a prefetch).
- **Read:** `PrefetchVirtualMemory` (Windows) / `madvise(MADV_WILLNEED)` or
  `MAP_POPULATE` (Linux) pulls pages into the page cache before the CPU faults on
  them.
- **Discard:** a flush and `VirtualUnlock` (Windows) / `MADV_DONTNEED` (Linux) lets the
  OS drop pages that will not be reused. Only shared file pages, which read back from the
  file: RAM storage and copy-on-write snapshots (written pages exist only in memory) are
  skipped, and only whole pages inside the range are dropped.

POSIX wants page-aligned addresses for `madvise`, and the data starts 64 bytes into the
mapping (the header): `PageRange.hpp` widens a range to the pages it touches (read-ahead) or
narrows it to the pages inside it (discard). Saves do not go through the mapping: `save()`
fsyncs the container it writes.

The workflow is: create (reserve space) -> prefetch -> compute -> discard.


## Export guard

A large object converted naively to a NumPy array would blow up RAM. The export guard
(`src/bindings/numpy_export_guard.hpp`, the one check and the one ceiling; `_internal/export_guard.py` asks it
through `_export_check`) is by size only: an export that would not fit in free RAM, or that exceeds
the `set_export_max_bytes` ceiling, raises. `allow_huge=True` skips the ceiling and the margin below
(`budget::Margin::none`), not the memory the machine has free. An export is an array in memory or a
refusal that points to `pc.convert_file`, for every class: values that are not plain dense storage are
written out into storage made in memory, which the array owns (`export_values`, bind_matrix.cpp). A refusal for free RAM is the
budget's one text (`budget::refuse`, below). "Free" keeps half the
reserve (at most half the default one, `budget::Margin::half`): the export may use PyCauset's
share of the reserve, never the machine's. Whether the object is
in RAM or in a file does not matter: file backing is automatic, so it is no reason to refuse
(F-016). See [[docs/functions/pycauset.to_numpy.md|pycauset.to_numpy]].

## File formats

There are two on-disk formats.

### `.pycauset` (snapshot container)

Portable, persistent storage for matrices and causal sets. The format is
`python/pycauset/_internal/container.py`; saving and loading, `persistence.py`.

- A fixed header (magic `PYCAUSET`, version, and A/B slot pointers).
- Two header slots, each with a CRC: the valid one with the highest generation is active. Every
  save writes a whole new file with both slots (a damaged one has a checked backup); the slots
  also leave room for in-place metadata updates, which no code makes.
- A typed, sparse metadata block (shape, dtype, structure, view state).
- A raw payload region at a stable, aligned offset so it can be mmap'd.

The payload is laid out exactly as it would be in memory (row-major dense, packed
words for bit matrices).

### `.pycauset-tmp` (session backing file)

Temporary storage for objects placed in files (large ones, or those that did not fit RAM).
Named `<prefix>_<pid>_<n>.pycauset-tmp`, so processes sharing a backing directory never collide (F-121), and the sweep can tell them from every other file. Managed by
`src/core/MemoryMapper.cpp`, which deletes the file when the storage's last owner goes.

- A 64-byte header (magic + version + reserved).
- The raw payload.

The header begins like a container's preamble (magic `PYCAUSET`, version 1) but the rest of
it is zero, so the container reader refuses a temporary file (its endian marker and header size
are 0).

### Typed metadata is the only schema

All metadata is a typed top-level map. The important namespaces:

- `view`: view state (scalar, transpose, conjugation).

### Derived values

Results of whole-matrix computations (determinant, slogdet, trace, sum, the matrix norms,
rank, eigenvalues, singular values; the inverse, eig / eigh's eigenvectors and the cholesky / lu / qr / svd factors while they are
in RAM and at most 64 MiB) are kept on the storage (`MemoryMapper`, shared by every view of the payload) and
returned on the next call: `include/pycauset/math/DerivedCache.hpp`. The storage carries a
version that `PersistentObject::ensure_unique` bumps before any write (it is the write gate of
copy-on-write), which drops every entry. Entries are keyed on the exact view (class, structure,
factor, conjugation, transposition) and the parameters, so a cached answer is bit-for-bit the
recomputed one; windows are not cached. `save` writes the scalar entries into the metadata
(`derived`: key, kind, values; the 128-bit integer sums as text) and the object-valued ones
(eigenvalue vectors, the inverse, eigenvectors, factorizations) as payload sections after the
payload (`derived_objects`: key, held form, and per part its offset, length, checksum, structure,
dtype, shape and view), and `load` restores them, each section only if its checksum matches; a
loaded snapshot is mapped copy-on-write, so its file never changes under them. The old cache went
stale on mutation and answered from user assertions (F-081). The user-assertion `properties` store is removed
(F-092): structure is the class.

## Matrix & vector hierarchy

The class hierarchy separates storage management from math:

```mermaid
classDiagram
    class PersistentObject {
        +shared_ptr~MemoryMapper~ mapper_
        +view: scalar_, is_transposed_, is_conjugated_
        +new_storage()
        +ensure_unique()
    }
    class MatrixBase {
        <<abstract>>
        +rows() +cols() +size
        +get_element_as_complex(i, j)
        +transpose()
    }
    class VectorBase {
        <<abstract>>
        +size
        +get_element_as_complex(i)
    }
    PersistentObject <|-- MatrixBase
    PersistentObject <|-- VectorBase
    MatrixBase <|-- DenseMatrixBase
    MatrixBase <|-- TriangularMatrixBase
    MatrixBase <|-- DiagonalMatrixBase
    MatrixBase <|-- IdentityMatrixBase
    DenseMatrixBase <|-- DenseMatrix~T~
    TriangularMatrixBase <|-- TriangularMatrix~T~
    TriangularMatrixBase <|-- SymmetricMatrixBase
    SymmetricMatrixBase <|-- AntiSymmetricMatrixBase
    AntiSymmetricMatrixBase <|-- HermitianMatrixBase
    AntiSymmetricMatrixBase <|-- BitClosureMatrix
    BitClosureMatrix <|-- BitClosure~T~
    TriangularMatrixBase <|-- BitScaledMatrix~T~
    HermitianMatrixBase <|-- SkewHermitianMatrixBase
    SkewHermitianMatrixBase <|-- SymmetricMatrix~T~
    DiagonalMatrixBase <|-- DiagonalMatrix~T~
    IdentityMatrixBase <|-- IdentityMatrix~T~
    VectorBase <|-- DenseVectorBase
    DenseVectorBase <|-- DenseVector~T~
```

The `...Base` classes are the Python classes, bound under the name without `Base`
(`DenseMatrixBase` is `pycauset.DenseMatrix`; one per structure, `.dtype` an attribute); the
templates are the per-dtype storage. `SymmetricMatrix<T>` is one class for the four packed
kinds (symmetric, antisymmetric, Hermitian, skew-Hermitian; its `kind_`), and derives from
every kind's base so that each Python class accepts it. `DenseMatrix<bool>` and
`TriangularMatrix<bool>` are bit-packed specialisations. Elements are read with `get(i, j)`
(stored values) and `get_element_as_complex` / `element_as_double` (through the view,
`math/ViewValue.hpp`); `set(i, j, v)` writes stored values after `ensure_unique()`.
A packed triangle's row offsets (`TriangularLayout`) are computed once, with its storage, and
shared by every object made over that storage (a clone, view, transpose, or a closure or cast
view of the bits): an O(1) view never recomputes the n offsets.

### Lazy metadata

Small operations avoid touching the payload:

- Scaling a matrix updates `scalar_`; it does not multiply every element.
- Transposing toggles `is_transposed_`; the backing bytes stay row-major.

`rows()` / `cols()` are logical (they account for the transpose). `base_rows()` /
`base_cols()` are the backing dimensions.

### Storage vs view

The disk bytes are the storage; the C++ object is a view that interprets them and
applies metadata (scalar, transpose). `mapper_->get_data()` is the raw pointer.

## Type system and dispatch

PyCauset does not silently widen your types: float32 in, float32 out. Mixing float32 with
float64 in arithmetic gives float32 too ("underpromotion", with a `PyCausetDTypeWarning`;
NumPy gives float64); linear algebra follows NumPy's LAPACK dtypes. The rules:
[[internals/DType System]].

Dispatch is templated, not virtual-per-element. At the operation level the code
picks the instantiation for the operand dtype. See [[internals/DType System]].

## See also

- [[guides/Storage and Memory]]: the user-facing guide.
- [[internals/DType System]]
- [[docs/classes/matrix/pycauset.MatrixBase.md|pycauset.MatrixBase]]
