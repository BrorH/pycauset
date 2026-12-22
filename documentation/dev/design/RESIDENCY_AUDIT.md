# Residency audit: how PyCauset decides where data lives (2026-12-18)

Written for the pattern review of the week's bug hunt (Tuesday 22 December at the latest). It
records how the engine decides today, on r2 at 72861f0c, what that costs when measured, and an
early recommendation. The findings are entries 520-534 (527-534: round 2, below) of the bug catalog (BUG_CATALOG.md, "The
week's speed and memory hunt"; mirror in the project files).

## How residency is decided today

There is no single owner. Six mechanisms decide, each with its own numbers.

| Decision | Where | Rule |
|---|---|---|
| RAM or file for a new object | `place_in_ram`, src/core/PersistentObject.cpp:66 | `bytes <= placement_threshold()` **and** (`bytes < 1 MiB` or `can_fit_in_ram(bytes)`) |
| The threshold | src/core/StorageUtils.cpp:14 | a constant 1 GiB (`set_memory_threshold`), or a per-thread override (`storage="ram"/"disk"`, the block layer). Not relative to the machine |
| Does it fit | `MemoryGovernor::can_fit_in_ram`, src/core/MemoryGovernor.cpp:389 | available > size + reserve (reserve = min(10% RAM, 2 GB)); twice the reserve while pressure is rising; only objects <= 64 MB while it is high |
| Available memory | `MemoryGovernor::refresh_system_stats` | MemAvailable, or the tightest cgroup's limit minus its usage (the page cache of PyCauset's own files counts as usage) |
| Pressure level | `MemoryGovernor::read_pressure` | PSI `some`/`full` stalls (the cgroup's `memory.pressure` where there is one, else **system-wide** `/proc/pressure/memory`), MemAvailable, dirty + writeback |
| Backing directory | `get_storage_root`, StorageUtils.cpp:44 | `cwd/.pycauset` unless `set_backing_dir`; the files are unlinked once mapped |
| Write-behind passes (msync + release) | src/core/WriteBehind.cpp:259 | `mapped + reserve > available`, or pressure, or half the dirty budget reported |
| Resident part | WriteBehind.cpp `resident_share` | Windows only: 3/4 of (available - 2 reserve) |
| Temporary bound for small-result ops | core/TempBudget.hpp (deleted: MEMORY_PLAN.md step 3) | 2x operands + result + 64 MB, or 0.5 x free memory |
| Per-kernel working memory | CausalMatrix.cpp:45 (available / 2), Products.cpp:260 (available / 4), CpuBlockKrylov.cpp:351 (available / 2), matrix_indexing.cpp:1280 (available / 2), RangeReader.cpp:82 (size + reserve <= available), export guard (available) | each kernel reads the free memory itself and takes its own fraction; none sees the others |

Things to know about the rules:

- **Placement is decided once, at creation, and never revisited** (kernels hold raw pointers,
  F-120). A result's place is decided before anything is known about how it will be used.
- **The threshold is absolute.** On a 64 GB machine with 60 GB free, a 1.1 GB result goes to a
  file; on a 4 GB laptop, a 0.9 GB result goes to RAM if the reserve allows.
- **Available memory, pressure and the write-behind read the same OS figures but count
  PyCauset's own files differently**: available already excludes their resident pages, the
  write-behind adds their full size on top (entry 521).
- **The pressure level is machine-wide on cgroup v1 and on hosts without a cgroup**
  (`/proc/pressure/memory`), so another program's stalls can move PyCauset's placement. Seen once
  during this audit (level high with 10.7 GB of a 12 GB limit available, while another process
  thrashed in its own cgroup), not reproduced by a simpler thrasher: an open question, not an
  entry.
- **Nothing budgets temporaries across an expression.** Lazy views avoid many, but any consumer
  without a node-aware route materializes its operand in full, and that operand is placed by
  the same rule as a user's result (entries 523, 524).

## What the measurements say

Machine: 4 cores, 15 GB, ext4 on a virtual disk (a cloud VM, Linux); memory limits by cgroup
v1 child groups. Every number is from `benchmarks/residency.py` (runs 20261218T184628Z and
20261218T185238Z in benchmarks/db): a fresh process per measurement; wall time, peak RSS growth,
`/proc/self/io` write_bytes / read_bytes, device sectors, live temporary files, write-behind
passes.

| # | Pattern | Headline |
|---|---|---|
| 520 | spill: fixed threshold | 1.1 GB results go to a file with 13 GB free: element-wise ops and copies 2.2-4.1x slower, every result written to the disk |
| 521 | spill: write-behind double count | a product that fits writes its result 3x (126 passes): 57.9 s against 33.6 s (write-behind off) and 30.0 s (RAM) |
| 522 | ooc: dense GEMM on mapped files | past the memory, A @ B reads 60x its inputs and writes 22x its result: 388 s against 30 s in RAM |
| 523 | spill: materialization of a lazy causal matrix | `sum(C, axis=1)` writes all the bits of a sprinkled set (1.34 GB at n = 150,000): 102x slower than `C @ ones` |
| 524 | spill: lazy expressions consumed whole | `(A+B) @ v`, `sum(A*B)`, `trace(A@B)`, `A+B+A`, window matvecs form n^2 temporaries; out of core each is a file |
| 525 | copy: import | `load_npy` copies the whole file into a temporary instead of mapping it |
| 526 | copy: no in-place operators | `A += x` makes a new full matrix (a new file past the threshold) |

Together with the hunt thread's 468 (matvec passes), 470 (transposed operand), 485/486 (bits
written out dense for products) and 476 (lazy operator written out dense), they share two root
causes:

1. **Residency is decided per object, by fixed or locally chosen numbers, before the use is
   known** (520, 521, and the per-kernel fractions). Each layer guesses the free memory on
   its own, and they disagree about what PyCauset's own files cost.
2. **The OS pager is the out-of-core algorithm.** Kernels written for RAM run unchanged on
   mappings; whenever their access pattern is not one front-to-back pass (GEMM, gemv_t, strided
   transposes, re-dirtying a result), the page cache thrashes (522, 468, 470), and the
   write-behind's releases make it worse (521, 522). Where a kernel was given explicit panels
   (RangeReader scans, #163's matvec panels, #157's tiled check) the cost drops to ~1 pass.

## Round 2: do the root causes hold beyond products? (entries 527-534)

Tested on the four families the first round had not measured, each with a 1.95 GB file-backed
matrix with the memory free and inside a 1 GiB (or 512 MB) limit, so that it does not fit
(`benchmarks/residency.py` cases `reduce`, `chain`, `linalg`, `io`; runs 20261218T201614Z to
20261218T204501Z).

| Family | What held up | What did not |
|---|---|---|
| Reductions | `sum`, `sum(axis=0 / 1)`, `max`, `norm`: one front-to-back pass, 1.0-1.4 s under 1 GiB, as with the memory free | `sum(A.T, axis=0)`: over 300 s and 118 passes (527, fixed: 1.04 s). Causal sets: 523 again for both axes |
| Lazy chains | `(A@B)@v`, `A@B@A@v`, `matrix_power(A, 3)@v` run as matvecs (0.04-0.06 s at n = 8,000); `eigvals_arnoldi` reads a matrix only by products | nothing new (element-wise results are eager, so `2*(A+B)` is 524's temporary, made before the call) |
| Eigen / solve | `solve`, `det`, `slogdet` at 1.15 GB write nothing: their working copy is LAPACK workspace, sized by `require_lapack_ram` (now the LAPACK entries' plan) | top-k eigen past the memory: one file pass per single-vector product, ~250 passes, 183 s against 7.4 s (528); `lu` / `qr` factors placed by the threshold, `lu`'s permutation a dense n^2 file (529) |
| Save / load | `save` of a file-backed matrix in free memory: one read, one write | every I/O path is two whole-object steps: export then write (531: `save_npy` refused past the memory), copy then save (532), checksum then copy (533), compute to a file then copy (530), decompress then copy (534) |

Verdict:

1. **Root cause 1 holds** wherever an object is created as a result (529, 530), and once more as
   a refusal: `save_npy` is refused by the export guard's own free-memory figure (531) although
   the write needs no memory at all. The ops that escaped it (solve, det) did so because their
   temporaries are not objects.
2. **Root cause 2 holds exactly as predicted**: every kernel that is one front-to-back scan
   costs one pass past the memory (reductions, save); every one that is not thrashes (527:
   strided, ~300x) or multiplies passes (528: one per product, where the block route reads once
   for four; 533: two scans that could be one).
3. **A third, smaller pattern**: the I/O layer composes whole-object steps instead of one
   streaming pass (530-534). It is not a residency rule but it lands on the same two costs (an
   extra full write, an extra full read) and on root cause 1 for the temporary in between.

## Early recommendation

The findings look conclusive enough to start on without waiting for Tuesday:

1. **One memory budget.** Replace the absolute threshold with a budget owned by the governor:
   RAM while the object fits the available memory less the reserve and what running kernels have
   claimed; kernels claim their working memory from the same budget instead of reading the free
   memory themselves. Count PyCauset's own file pages once.
2. **Out-of-core kernels by panels, not by mapping.** Every kernel that is not a single
   front-to-back scan gets a panel route when an operand is file-backed and does not fit
   (GEMM first: 522 is the largest cost measured), using the RangeReader machinery.
3. **Temporaries are part of the plan.** Node-aware consumers for the lazy forms that exist
   (sums into matvec / reductions, causal matrices into axis sums), and in-place operators.
4. **I/O as one streaming pass** (round 2): `save` computes its checksum in the copy and
   writes a computed result straight into its section; `save_npy` / `convert_file` /
   `load_npz` stream or map instead of exporting or copying whole.
5. **Block products for every stored structure** (round 2): the 4-wide block pass that the
   causal closures have, for dense and packed files, so top-k eigen past the memory reads the
   file once per four products (528).

Round 2 does not change the recommendation; it widens items 2 and 3 and adds 4 and 5. The
write-behind double count (521) is fixed, `load_npy` (525) maps the file on request
(`mmap_mode="c"`), and the transposed axis reductions (527) read the transpose as stored; all
three are local and did not need to wait for the revamp.
