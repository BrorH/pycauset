# Storage and Memory

PyCauset lets you work with matrices that don’t fit in RAM by storing their data on disk and letting the operating system load pieces as you touch them.

If you’re comfortable with NumPy, this will feel familiar: you use normal indexing (`M[i, j]`), shapes, and transpose views (`M.T`). Nothing “auto-saves” behind your back, saving is explicit.

Most of the time you don’t need to think about file layouts or memory maps. You just create matrices, use normal indexing (`M[i, j]`), and call `save()` / `load()`.

In examples below, assume `import pycauset as pc` unless shown.

## Quickstart: save and load

### Create → save → load

```python
import pycauset as pc

M = pc.zeros((5000, 5000), dtype=pc.int32)
M[0, 0] = 42

pc.save(M, "my_matrix.pycauset")
N = pc.load("my_matrix.pycauset")

assert N[0, 0] == 42
```

## A simple mental model: “data bytes” + “info bytes”

Most PyCauset objects have the same basic structure on disk, and the stored file can be broken into two sections:

- **Payload (data bytes):** the matrix/vector entries themselves.
- **Metadata (info bytes):** small structured information that explains what the payload means (shape, dtype, layout) and how to interpret it (transpose, scalar, conjugation).

The important consequence is that PyCauset can scale because it does *not* require the payload to be in RAM all at once. The operating system will automatically keep recently-used parts in memory.

### A concrete example

Suppose you create and save a matrix:

```python
M = pc.zeros((2, 3), dtype="float32")
M[0, 1] = 20
pc.save(M, "M.pycauset")
```

Conceptually, the saved file contains:

- **Payload (data bytes):** the raw 2×3 float32 numbers stored as bits.
- **Metadata (info bytes):** small information like:
   - shape: 2 rows, 3 cols
   - dtype: float32
   - view-state: “not transposed”, “scalar = 1.0”, etc.

You can think of metadata like the “label on the box” and payload like “what’s inside the box”.

### Why this matters

This specific format enables two user-facing behaviors:

1) **Gigantic matrices actually work:** the payload lives on disk and is paged in as needed.
2) **Some operations are instant:** things like transpose or scaling can be represented by changing metadata (no rewrite of the large payload).

## Structure and metadata

What a saved object carries: shape, dtype, its structure (the class: `TriangularMatrix`,
`SymmetricMatrix`, `HermitianMatrix`, `DiagonalMatrix`, ...; or build one with
`pc.symmetric(...)`, `pc.hermitian(...)`, `pc.diag(...)`), the view state, and for causal
sets the spacetime and seed. Structure is part of the storage, so it cannot disagree with the
values.

Some computed values are kept with the matrix until it changes (see "Computed values are
remembered" below); a result always reflects the current values, also after `M[i, j] = v`.

## Where backing files go (temporary storage)

A **backing file** is the on-disk file that holds a matrix’s payload bytes while you work.

Why it’s needed:

- It lets PyCauset memory-map the payload, so matrices can be larger than RAM.
- It gives the OS something concrete to page in/out (instead of forcing PyCauset to keep all bytes in Python-managed memory).

When PyCauset needs to create these backing files automatically, it uses a storage root directory:

- Default: a `.pycauset/` directory under the working directory at import (a later `os.chdir` does not move it). It is created with the first file-backed object, not at import.
- To change it: call `pc.set_backing_dir(...)` once after import (and ideally before allocating large matrices).

Example:

```python
import pycauset as pc
# Call once, early in your program.
pc.set_backing_dir("pycauset_tmp")  # e.g. r"D:\pycauset_tmp" or "/scratch/pycauset_tmp": a disk with room
```

A new backing file reserves its disk space when it is made. When the disk has too little room,
the call raises `MemoryError` at once, naming the bytes it needs and the bytes free, and no file is
left behind. Give `set_backing_dir` a disk with more room, or work in smaller pieces.

**A guard against runaway temporaries.** A matrix-vector product (`M @ v`, `v @ M`) returns
n values, and the storage it creates for itself on the way is bounded: by about twice its
operands' own storage, or half the memory free at the time, whichever is larger. A route that
would need more (a matrix written out in a wider dtype: a causal matrix of 200,000 elements as
dense int64 is 320 GB) raises `MemoryError` before anything is allocated or written, instead
of filling the machine's memory and disk. The message says so; please report such a call.

A temporary backing file (`<prefix>_<pid>_<n>.pycauset-tmp`) belongs to its storage: it is deleted when the last
object using it goes (a matrix and its views share one). `del` a big intermediate and its
disk space comes back. `del` returns at once; on Windows the system first writes the pages
the result changed and had not yet written to its file, deleted as it is, on a thread of
PyCauset's own, so the free space shows it later: a few seconds for a result written in one
pass (6.7 GB: about 6 s), but up to about 50 s for a sprinkled causal matrix (1.3 GB at
n = 150,000), so a loop that sprinkles and deletes holds several of them on the disk at once. A new
file that needs that space waits for it. The file's
name leaves the directory as soon as it is made (the
data stays reachable through its mapping, and `A.backing_file` still names it), so its space is
freed when the process ends however it ends, a killed run included (Ctrl-Break, Task Manager,
`kill -9`); the disk's free space counts it while it lives, a listing of the directory does not
show it. (On Windows this needs NTFS; on another file system, such as FAT32 or exFAT, the file
stays in the directory while it is used.) PyCauset also sweeps the directory
(not its subdirectories) for leftover files with exactly that name form; no other file is
touched:

- **On import** (and on `set_backing_dir`): files of earlier runs that crashed or were killed.
- **On interpreter exit**: anything still there from this run.

Files of other processes that are still running are left alone (the pid is in the name), and a
forked child (`multiprocessing`'s `fork` start method) never deletes its parent's files.
To keep a matrix, save it (`pc.save`).

A forked child inherits the parent's objects. One in RAM is the child's own copy, but a
file-backed one maps the same file: **the child's writes into it show in the parent** (and the
parent's in the child). Which objects are file-backed depends on their size and the free RAM, so
in a forked worker write only into objects it made itself (`A.copy()` first), or use the
`spawn` start method, which sends copies.

Forking while another thread is inside a PyCauset call is safe: the fork waits for that thread's
BLAS or LAPACK call in progress to finish first (usually milliseconds; one large product can take seconds).
(NumPy's OpenBLAS does not: a NumPy solve running in another thread when the process forks
never returns.)

## RAM or file: decided when an object is made

Each new matrix or vector is placed once, when it is created: in RAM if it is below the
memory threshold and fits the free RAM (minus the memory reserve), otherwise in a temporary
memory-mapped `.pycauset-tmp` file in the backing directory. An object below 1 MiB that is below
the threshold stays in RAM even when the free RAM is below the reserve: as a file it would free
next to nothing and cost a file's creation and removal (milliseconds) each time. It stays where it was placed: PyCauset
does not move existing objects to disk to make room (an operation in progress reads their
memory directly), so under memory pressure it is the new results that go to files.

The **memory reserve** is RAM PyCauset leaves free for the rest of the machine (10% of the RAM
the process may use, a container's limit included; at most 2 GiB; `pc.set_memory_reserve(bytes)`,
`0` to use everything). It is the floor, not the whole headroom: PyCauset also follows the
operating system's own measure of memory pressure (on Linux, PSI: how much of the time programs
wait for memory; on Windows, its low-memory notification), and the machine's unwritten file
data. So the headroom adapts to the machine and to whatever else runs on it, without a setting
and without any outside tool:

- **Unwritten data stays small.** While a result is written into a file, PyCauset writes its
  pages to disk as it goes and keeps at most about two seconds of the disk's writing unwritten
  (measured as it runs; at least 256 MB, at most 1/16 of the RAM; 64 MB while memory is short).
  Written pages are released from the process at once: they are the OS's to reuse.
- **When memory gets short, PyCauset gives way.** New objects go to files (only objects up to
  64 MB still go to RAM while memory is short), the part of a large file PyCauset keeps in
  memory for repeated passes (Windows) is halved, then released, and grows back only once
  memory is plentiful again.
- **It pauses while it is what grows.** When memory is short and PyCauset's own memory or
  unwritten data is what grows, its kernels wait between chunks for as long as that holds; they
  go on once memory comes back. If PyCauset has given back all it can and memory stays short
  (another program holds it), it goes on taking nothing more, and pauses again as soon as it
  grows. Ctrl-C ends a pause.

The machine then slows to the disk's speed instead of freezing; values never depend on any of
it. Measured on a 16 GB Linux machine (a sprinkle into a 24 GB file, then a scan): PyCauset's
share of the memory stayed under 0.3 GB, the time programs waited for memory under 2%, and a
16-32 MB allocation by another program under 0.25 s throughout (before: 13 GB held, waits up to
12% of the time, allocations up to 1.5 s). `tests/scale/test_memory_safety.py` checks it on
each machine, also with another program taking 40% of the memory mid-run and inside a container's
memory limit. Reading
a file larger than RAM is handled the same way, and PyCauset keeps the first part of such a
file in memory (as much as fits beside the reserve, while memory allows) so repeated passes read
only the rest from disk. An
operation interrupted by a shutdown or power loss starts again from the beginning (saved
`.pycauset` files are safe: a save replaces the old file in one step).

### Long calls: the progress bar and Ctrl-C

Any operation that runs longer than 5 seconds shows one line on stderr, rewritten in place twice
a second and erased when the operation ends:

```
pycauset eigenvalues          [#########-----------]  44%  1 min 05 s spent, ~1 min 21 s left
```

It names the operation (`eigenvalues`, `determinant`, `matrix product`, `sprinkling`, `save`,
`export to NumPy`, ...), shows a bar, the share done, the time spent and the time left. The
share comes from the loop running at the time (rows, blocks or panels done) or, for one LAPACK
routine, from an estimate: the routine's work over this machine's speed, learned from the last
call of its kind (the first call's estimate is rough, the next ones close). An operation of
several stages names the stage running after its name, each stage with its own bar:

```
pycauset save: computing a lazy result  [#########-----------]  45%  4 s spent, ~5 s left
pycauset save: writing                  [####----------------]  21%  9 s spent, ~31 s left
pycauset load: checking the checksum    [################----]  80%  1 s spent, ~0 s left
```

Within a stage the share never goes back. Until an estimate exists the line says `estimating
time left...`; where none can be made (an iterative eigensolver that cannot tell how far it is,
a stage of several loops) the bar shows a moving block and `time left unknown`, with the time
spent. `pc.set_progress(False)` turns the line off (on by default); nothing else changes.

**Ctrl-C** stops any long call (`KeyboardInterrupt`; its temporary results are deleted). The
engine works on a thread of its own while the Python thread watches it, so Ctrl-C is seen at
once: every loop of the engine checks between its pieces (well under a second), large products
run in panels with a check between them, and the LU behind `solve`, `det` and `inv` checks
between its steps. Measured on a 20-thread machine: a dense `A @ B` (n = 11,000), `solve`,
`det` and `inv` (n = 11,000-16,000), `matrix_power(C, 3)` and `eigvals_arnoldi` stopped within
0.5-1.3 s. One LAPACK routine cannot be stopped inside: `eigvalsh`, `eigh`, `eig`, `eigvals`,
`svd` (and `svdvals`, `pinv`, `matrix_rank`, `cond`, `norm(A, 2)`, which use it), `qr`, `lstsq`
and `cholesky` stop when their routine ends. For them Ctrl-C prints at once
`pycauset eigenvalues: stopping (Ctrl-C) when its current BLAS / LAPACK step ends, in about 25 s`,
and the `KeyboardInterrupt` follows then. Once Ctrl-C is seen the progress line is not drawn
again, so that notice stays the last line until the call ends.

## `.pycauset-tmp` vs `.part` vs `.pycauset`

You may see these extensions in your backing directory:

- `.pycauset-tmp`: temporary backing files that hold a 64-byte header and the **payload bytes** during a session (objects placed in a file at creation; the live Python object keeps the metadata). Not a snapshot: to keep the data, call `save()`. Their names carry the process id, so several processes can share one backing directory.
- `.<name>.<random>.part` (hidden, next to the file being saved, not in the backing directory): the staging file of a `save()` in progress. The finished container replaces the target in one rename; a save that was killed can leave one behind, and it can be deleted.
- `.pycauset`: a **snapshot container** you created explicitly via `save()`.

## NumPy conversion safety: when materialization is allowed

PyCauset protects you from accidental full materialization when converting to NumPy:

- **Snapshot-backed objects** (`.pycauset`): `np.asarray(obj)` is allowed and returns a copy.
- **Objects in RAM**: `np.asarray(obj)` is allowed and returns a copy.
- **Size guard**: `np.asarray(obj)` raises when the array would not fit in free RAM, or exceeds the ceiling set with `pc.set_export_max_bytes(bytes)`; RAM- and file-backed objects are treated alike. `pc.to_numpy(obj, allow_huge=True)` opts out.

Takeaway: only the size decides; a conversion that would not fit needs the explicit opt-in, wherever the object lives.

## The memory pool

A new result's storage is fresh memory, and the operating system sets up each 4 KB page on its
first write (a page fault): for an 8 MB result that takes about as long as the arithmetic. The C
library usually reuses freed memory for the next result, but it also hands memory back to the
system now and then, and the next result pays the setup again, so the same call can vary 2-5x.

PyCauset therefore keeps freed RAM storage blocks of at least 128 KiB in a pool and gives the most
recent block of the right size to the next result. Repeated work (loops, iterative methods,
parameter sweeps) then runs at a steady speed, large results most of all: blocks of 32 MiB
and more are otherwise fresh memory every time (`A + B` of two 2048 x 2048 float64 matrices
4-5 ms, 1.4-1.9 ms with the pool). The pool holds at most a set number of bytes, 256 MiB by
default, dropping the oldest blocks first; a block larger than half the limit is not kept, so a
very large matrix's memory goes back to the system when it is freed:

```python
import pycauset as pc

before = pc.set_memory_pool(1024**3)   # keep up to 1 GiB of freed storage
info = pc.get_memory_pool()           # {"limit": ..., "held": ...}
pc.set_memory_pool(0)                 # off: frees what it holds
pc.set_memory_pool(None)              # back to the default (256 MiB)
```

File-backed storage is not pooled. A reused block is cleared wherever zeroed storage is needed
(`pc.zeros`, a structured matrix's empty part); results that overwrite every element skip it.
The kernels' own working buffers of 128 KiB and more (a tile of rows read out of a structured
matrix) come from the same pool: on Windows the system heap hands such a block's pages back
when it is freed, and a comparison of two 1024 x 1024 triangles varied between 0.2 and 1 ms.
See [[docs/functions/pycauset.set_memory_pool.md|pycauset.set_memory_pool]].

## Out-of-core execution and IO traces

Operations run directly on the storage: for file-backed matrices the operating system pages
data in and out, and results that do not fit in RAM go to files
([[internals/Out of Core|Out of Core]]). Factorizations and eigen problems are the
exception: they copy the matrix into RAM, except the eigen functions with `k`, which read it
through products only
([[guides/Linear Algebra Operations|Linear Algebra Operations]], "Size limits").

With `pc.set_io_trace(True)` (off by default: it costs about 2 µs per named call),
`pc.last_io_trace(op)` reports what a call read and how it ran: each operand's shape, dtype
and storage (`"memory"`, `"file"`, `"temp"`, or `"pending"` for a product not computed yet) and the kernels the engine ran
([[docs/functions/pycauset.last_io_trace.md|pycauset.last_io_trace]],
[[docs/functions/pycauset.set_io_trace.md|pycauset.set_io_trace]]).

## Snapshots vs working copies

The biggest user-facing rule is: a `.pycauset` file is treated as an **immutable snapshot**.

A "snapshot" is a saved, read-only point-in-time artifact. Loading a snapshot gives you an object that *reads from* that file, but editing the object does not “edit the file”.

This is intentionally NumPy-like: `np.load(...)` gives you an array in memory; mutating it doesn’t rewrite the file on disk. PyCauset keeps the same principle, even though the payload may be disk-backed.

- `pc.load(path)` gives you an object backed by that snapshot.
- Mutating the object does **not** implicitly overwrite the object saved at `path`.
- If you want a new persisted version, explicitly `pc.save(obj, new_path)`.

Why this exists: it protects expensive “baseline” snapshots from accidental overwrite during exploratory work.

`pc.save` writes a checksum of the values into the file, and `pc.load` checks it: a file
changed or damaged since it was saved (one flipped bit on a disk or in a copy) raises
`ValueError` instead of loading as a different matrix. The check reads the whole file once,
sequentially. For a file larger than RAM of which you will read only a part,
`pc.load(path, verify=False)` skips it and opens the file in O(1) time.

## Computed values are remembered until the matrix changes

`pc.determinant`, `pc.slogdet`, `pc.trace`, `pc.sum`, `pc.norm` (the matrix norms of order 1,
`inf`, 2, -2 and `'nuc'`; the default Frobenius norm is one pass and is not kept),
`pc.matrix_rank`, `pc.eigvals` and `pc.eigvalsh` keep their result with the matrix's storage;
`pc.inv`, `pc.eigh`, `pc.eig` and the factorizations (`cholesky`, `lu`, `qr`, `svd`) keep theirs
while it is at most 64 MiB. Asking again for the same
matrix (and the same view of it: `A`, `A.T` and `2 * A` are separate entries) returns the
stored value at once. Any write to the matrix (`A[i, j] = x`, a slice assignment, `fill`,
`set_identity`) discards every stored value before the data changes, so an answer is always
the one a fresh computation would give. Slices (`A[1:4, 2:6]`) are not cached.

A scaled, transposed or conjugated view of the same storage is answered from a stored value
without recomputing, where the quantity follows from it: with `det(A)` stored,
`det(2.5 * A)` is `2.5**n * det(A)`, `pc.eigvals(-1j * A)` is `-1j * eigvals(A)` (in the
same order; for a complex128 `A`, whose multiple is a view), `pc.inv(A.T)` is a transposed view of the stored inverse and `pc.norm(A.T, 1)` is
`pc.norm(A, np.inf)`. This covers `determinant`, `slogdet`, `trace`, `sum`, matrix norms,
`matrix_rank` (default tolerance), `eigvals` and `eigvalsh` (`eigvalsh` with real factors,
reversed for a negative one; both through a transposition only for symmetric, Hermitian,
diagonal and identity matrices: LAPACK orders a general matrix's eigenvalues and its
transpose's differently),
`svdvals` and `inv`, and the closures of a causal matrix (`0.5j * (C - C.T)`,
`C - C.T`, `0.5 * (C - C.T)` are one pattern times a factor). float64 and complex128 views
share values; integer and bool views share only through a transposition, and float16, float32
and their complex dtypes only through a negation, conjugation or transposition (a multiple's
values are rounded to that precision, so they are not exactly the factor times `A`'s). A derived answer can
differ from a fresh computation in the last digits (one or two roundings: `2.5**n` and the
product), as NumPy's own results for `A` and `2.5 * A` do; a transposition alone gives the same
bits. The derived answer is then stored for that view, so asking again returns the same value.

`pc.save` writes the stored values (eigenvalues and a stored inverse included) into the file, and `pc.load`
brings them back: a determinant that took an hour is there again after loading. A write to the
loaded matrix discards them as usual (the file itself never changes). They are only brought
back by the same PyCauset build that saved them (another version may compute differently),
and only for the payload they were computed from: after an edit by another tool (e.g.
`np.memmap` on the `.pycauset` file) `pc.load` raises (the checksum above), and
`pc.load(path, verify=False)` loads the file with them dropped, with a
`PyCausetStorageWarning`, recomputed when asked for. Under `verify=False` a file with saved
values still has its payload read once for this (O(n²), against the O(n³) of a determinant).

```python
import pycauset as pc
import numpy as np

A = pc.matrix(np.random.default_rng(0).standard_normal((300, 300)))
d1 = pc.determinant(A)   # computed
d2 = pc.determinant(A)   # stored value
A[0, 0] = 1.0            # discards it
d3 = pc.determinant(A)   # computed again, for the new data
```

## Pickling (multiprocessing, joblib, `copy.deepcopy`)

Matrices, vectors and causal sets pickle: the values (an explicit copy, so the export ceiling
does not apply) and the structure class, rebuilt in RAM or a temporary file by the usual rule.
A bool matrix (a causal matrix) is pickled as packed bits, about twice its saved file (the empty
half of a triangle is included); other dtypes as their values, a structured class as its dense
values, so `pc.save` is the smaller form for large structured matrices. An identity or unit
vector pickles its factor only. A pickle is not a snapshot: it carries no checksum.

## Metadata-driven “views” (fast operations without rewriting payload)

A **view** is a matrix/vector object that **shares the same payload bytes** as another object, but carries different *metadata* that changes how those bytes are interpreted.

Creating a view is often $O(1)$ because PyCauset only needs to allocate a small wrapper + update metadata. The large payload file is not rewritten or copied.
This is the same basic idea as NumPy’s transpose: `M.T` is not a deep copy.

### What counts as a view?

These are typical metadata-only transforms:

- **Transpose**: toggles a transpose flag (e.g. `M.T` / `M.transpose()`).
- **Conjugation**: toggles a conjugation flag (e.g. `M.conj()`).
- **Scalar scaling**: stores a scalar multiplier in metadata (e.g. `3 * M`).

### Where does the cost go?

The “work” is deferred until you actually read/compute:

- On element access `V[i, j]`, PyCauset maps that request back to the base payload and applies the view-state.

Concrete intuition:

```python
M = pc.zeros((2, 3), dtype="float32")
V = M.T

# Same payload; different interpretation:
# V[i, j] reads the bytes for M[j, i].
assert V[1, 0] == M[0, 1]
```

This is why the container format reserves a `view` namespace in metadata: view-state is part of the object’s meaning, and it must survive `save()` / `load()`.

**What a write costs while a view is alive.** Views are values: a write into `M` must not show
in `V`. While any view, slice or lazy result shares `M`'s storage (even a 2 x 2 slice that does
not contain the written element), the first write into `M` moves `M` to a full copy of its
storage, in RAM or, for a file-backed `M`, in a new temporary file of the same size; later writes
go to that copy. A loop that takes a slice and then writes each time copies the whole matrix
each time (n = 2000: seconds, where NumPy's in-place write takes microseconds): drop the view
first (`del V`), or take copies (`M[i:i+1, :].copy()` is not shared). Near a full disk the copy
of a file-backed matrix can fail with `MemoryError`.

## Multi-file snapshots: BlockMatrix sidecars

Most objects persist as a single `.pycauset` file. Block matrices are the main exception.

When you save a block matrix, PyCauset writes:

- the container file, and
- a sibling sidecar directory `path + ".blocks.<token>"` containing child block snapshots: a new
  one per save, named in the container's manifest. An overwrite replaces the container
  atomically and only then deletes the previous directory, so a crash leaves the old snapshot
  whole.

The block manifest pins each child’s `payload_uuid` so mixed-snapshot loads fail deterministically.

Practical rule:

- To move/copy a saved block matrix, copy `X.pycauset` **and** its `X.pycauset.blocks.<token>/`
  directory (keep both in one directory; the name must stay as it is).

## Format interoperability (what we support)

PyCauset ships one canonical snapshot format and a minimal NumPy bridge for pipelines:

- `.pycauset`: canonical snapshot container (always supported).
- `.npy` / `.npz`: import/export supported via `pc.convert_file`, `pc.load_npy`, `pc.load_npz`, `pc.save_npy`, `pc.save_npz`.

Example (snapshot → npy → snapshot; the `.npy` export builds the whole NumPy array in RAM first):

```python
pc.save(pc.zeros((3, 3)), "A.pycauset")
pc.convert_file("A.pycauset", "A.npy")
pc.convert_file("A.npy", "A_roundtrip.pycauset")
```

Routing rules and guardrails:

- `.npy`/`.npz` exports honor the same size guard as `np.asarray` (pass `allow_huge=True` to build the array in RAM anyway; otherwise the export raises).
- `.npz` imports default to the alphabetically first key; pick a named entry with `key=` (`pc.load_npz`) or `npz_key=` (`pc.convert_file`).
- `pc.convert_file(src, dst, ...)` infers formats from suffixes and converts between `.pycauset` and `.npy`/`.npz` without you having to write load/save boilerplate.

### Future format targets (not in this release)

- **MatrixMarket `.mtx`**: common sparse/text interchange; useful for scientific benchmarks.
- **MATLAB `.mat`**: prevalent in engineering/scientific workflows.
- **Parquet / Arrow / CSV**: tabular interop for pandas-style pipelines; CSV primarily for debugging/sanity checks.
- **HDF5/NetCDF** (under evaluation): only if a stable, low-maintenance reader fits the maintenance budget.

These are roadmap candidates; support will be added only when implemented and documented.

## File format and debugging (advanced)

If you’re writing tooling, debugging a corrupted file, or just curious about the exact on-disk layout, see:

- [[internals/PyCauset Container Format.md|PyCauset Container Format]] (canonical `.pycauset` format spec)
- [[internals/Storage Semantics.md|Storage Semantics]] (developer-facing semantics and runbooks)

### Copying snapshots correctly

- For a plain matrix snapshot, copying the single `X.pycauset` file is sufficient.
- For block matrices, also copy `X.pycauset.blocks.<token>/`.

## Memory efficiency (why causal sets fit)

Storage format is only half the story: PyCauset also uses domain-specific representations (bit-packing, triangular storage) so the payload itself is smaller.

See:

- [[guides/Causal Sets.md|Causal Sets]]
- [[guides/Matrix Guide.md|Matrix Guide]]
- [[guides/Performance Guide.md|Performance Guide]]

## NumPy Interop & Memory Risks

While PyCauset matrices can be terabytes in size, standard NumPy arrays must fit largely in RAM.

**Interaction Warning:** passing a huge file-backed matrix to `np.array(M)` or `pycauset.to_numpy(M)` attempts to load the **entire payload** into system RAM.

To prevent accidental crashes, an export that would not fit in free RAM raises (or one above
the ceiling you set with `pycauset.set_export_max_bytes`); whether the matrix is in RAM or in
a file does not matter. `pycauset.to_numpy(M, allow_huge=True)` skips the check. Prefer
processing data within PyCauset where possible: it manages tiling and paging automatically.

See [[guides/Numpy Integration.md|Numpy Integration]] for details.

## See also

- [[docs/functions/pycauset.save.md|pycauset.save]]
- [[docs/functions/pycauset.load.md|pycauset.load]]
- [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]
- [[internals/Storage Semantics.md|Storage Semantics]]
- [[internals/Memory and Data.md|Memory and Data]]
- [[internals/PyCauset Container Format|PyCauset Container Format]]

## Crash consistency

PyCauset employs several mechanisms to minimize data loss in the event of a power failure or crash:

1.  **Whole-file replacement**: every `save()` writes a complete new file (payload and both metadata slots) next to the target and renames it over the target, so a reader sees the old file or the new one, never a mixture.
2.  **Explicit Flushes**: `save()` fsyncs the container before renaming it into place, and the directory after.
3.  **Header Protection**: All backing files include a versioned header to prevent partial or corrupt files from being misinterpreted as valid data.
