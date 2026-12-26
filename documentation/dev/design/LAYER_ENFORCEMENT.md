# Layer enforcement: making a bypass of a shared layer impossible

Maintainer request (2026-12-24, after the shared-layer audit): "It should be impossible in the
future for us to implement something which bypasses these shared layers ... this is the main
priority of the entire development." And: "Also need protocols for asserting that future shared
layers can fit into this scheme."

The audit (project files `analysis/shared-layer-audit/`) found that every shared layer had
routines that fit it and went around it. The independent measurement
(`analysis/one-pass/VALIDATION.md`) found the same from the other side: 1,974 of 2,788 atlas
cells read their operands past the shared reader, and a structure check held 40 GB of scratch
no plan knew about. The guards we had (regex counts in `tools/check_*.py`, review, CLAUDE.md
rules) did not stop it: they see spellings, not behaviour, and anyone could raise a count with
`--update`.

This note is the plan of record for the enforcement. The procedure for a new layer is
`documentation/project/protocols/Adding Shared Layers.md`. The run-time half (the I/O ledger and
the CI meter) is built by the "reads and writes repeat" work (`IO_LEDGER.md`, `ONE_READ_PATH.md`);
this note owns the build-time half and the table both halves read. §4 states what "reads once"
means and how the two halves and the plan hold it together.

## 1. What "impossible" means here

A bypass must fail **the build or CI**, by construction, not by someone noticing. Three kinds of
bypass were found, and each needs its own kind of lock:

| Kind | Example | Why the old guards missed it | Lock |
|---|---|---|---|
| **Goes around** a layer | a kernel writes its result through `data()`; `kron` allocated with no plan | the call site looks like any other pointer use | a **key** (§2): the bypass does not compile |
| **Uses it in part** | the slab LU makes a plan and sizes its tiles from the shape; a structure check has a plan and 40 GB of scratch outside it | the layer is called, so every check is satisfied | a **registry column** held at run time by the ledger and the meter (§3, §4) |
| **Decides again** what the layer decides | about 45 result-dtype rules outside the resolver | the decision is ordinary code | a **one-maker type** (§2.4) and the syntax-tree checker (§5) |
| **Nothing is bypassed and the layer decides badly** | `inv` at n = 54,000, fully on the plan, read 7.3 passes: the plan kept the result in memory and sent the factor, which the solve sweeps, to a file | every lock is satisfied; only the device's byte count shows it | the layer's own decision is **predicted, bounded and measured** (§4) |

The honest limit: no mechanism stops a person with write access who sets out to defeat it. So
the guards are a short, named set of files (§6); changing one takes a label that is not the
author's to give, is judged by the base branch's copy of the check, and is written to a log the
maintainer reads. A bypass can be deliberate. It cannot be an accident, and it cannot be quiet.

## 2. Keys: the bypass does not compile

A function that hands out what only a layer may hold (a writable pointer into storage) takes a
**key**. A key is a type that only its macro makes, and the macro compiles only in the layer's
own files and in the files of a legacy list:

```cpp
T* DenseMatrix<T>::data(key::Raw);            // writable storage: the sink's to hand out
const T* DenseMatrix<T>::data() const;        // reading (open until the read key, §2.2)
uint64_t* w = bits.data(PYCAUSET_RAW);        // compiles in a layer file or a legacy file only
```

How a key knows its file (`include/pycauset/core/Keys.hpp`):

- `key::Raw::here(std::source_location = current())` is a `consteval` function. The file comes
  from the compiler, never from an argument, so a key cannot be made for another file's name.
- It compares that file with the layer's files (`kLayerFiles`) and the legacy list, anchored at
  the repository root (`PYCAUSET_SOURCE_DIR`, set by `cmake/enforcement/Enforcement.cmake`). A
  file not on either list gets a compile error that says where to write instead.
- The compiler is given paths in three forms and all three resolve to the same file: absolute
  (Makefiles; MSVC with `/FC`), relative to the build directory (Ninja with the build inside the
  tree, as CI builds; ccache's base directory), relative to the root (a packager's prefix map).
  `cmake/enforcement/path_forms.cpp` holds every form and every look-alike as `static_assert`s.
- A path that resolves to none of them is refused: the build then fails loudly, in the layer's
  own files first. It never passes silently.

A key is copyable on purpose: a granted file may pass its key to a helper. The file that made
the key stays accountable for the write.

### 2.1 Writable storage (the shared writer): built

`key::Raw` is on every writable storage pointer: the non-const `data()` of the dense, bit,
symmetric, triangular and diagonal classes and the vectors, `MemoryMapper::get_data()`,
`access::Layout::writable_row()`, `with_blas_data`. The const forms stay open: a non-const object
asking `data()` without a key gets the read pointer.

Layer files: `core/`, `matrix/`, `vector/`, `math/Access.hpp`. Legacy list
(`core/LegacyRawGrants.inc`): 33 files with 161 uses, the audit's W list. A file leaves the list
the day its writes go through `io::Stored` / `io::write_rows`.

Per-file grants alone would let a legacy file grow a new raw writer. So the uses are counted
(`raw_keys` in `tools/check_memory.py`): a file's count only goes down, and a file on the list
with no use left fails until its line is removed.

What the compiler does not see is closed by `tools/check_layers.py`: no `const_cast` outside the
layer files (the read pointer made writable; the four that existed are gone), no
`std::source_location` and no `#line` in the engine, no key type used otherwise than as a
parameter, no definition of the macros that anchor the grants.

### 2.2 Reading storage (the stored-rows source): the read key, phase 1b

*Built (2026-12-25), on the reader rewrite's first PR.* `key::Read` (`PYCAUSET_READ`) is on the
read pointers: the const `data()` of the dense, bit, symmetric, triangular and diagonal classes and
the vectors, and `MemoryMapper::get_data() const`. A keyless `data()` no longer exists. That also
ends the trap of the write key, where a keyless `.data()` on a non-const object resolved to the
const overload.

The read layer's files (`kReadFiles`) are the storage layer's, the value reader
(`src/math/Values.hpp`, which every family reads through) and the C++ tests. The legacy list
(`core/LegacyReadGrants.inc`) is the reader rewrite's work list: 24 files with 126 uses
(`read_keys` in `tools/check_memory.py`, which only go down), measured by the compiler and not
estimated. A file leaves the list when its reads go through the value reader or the stored-rows
source. Planted: `read_outside_grant`, `mapper_read_without_key`, the pair
`root/src/{core,math}/…_read`, and `write_through_read_pointer`, which now fails because a
keyless pointer no longer exists.

*Not yet closed:* an `access::Layout` still carries a public `base`, `at()` and `stored_row()`,
so a kernel holding a layout reaches the bytes without the key (`read.values` stays open). The
layout goes behind the key when the value reader is its only holder (ONE_READ_PATH.md phase C).

### 2.3 Working memory (the plan's claim): the scratch key, phase 1c

Two halves: the pool's raw blocks are locked at compile time, and the charged form is held to the
claims at run time.

*The key (built, 2026-12-25).* `core::pool_acquire` and `pool_acquire_aligned` take `key::Scratch`
(`PYCAUSET_SCRATCH`), granted to core alone (`kScratchFiles`: `include/pycauset/core/`,
`src/core/`; the legacy list `core/LegacyScratchGrants.inc` is empty, since no file outside core
took a raw block when the key came). A raw block is memory charged to no plan. A kernel takes its
working memory as `core::PoolScratch<T>(n)`, which charges the governing plan of the thread that
takes it (workers included). Planted: `pool_outside_core`, the pair `root/src/{core,math}/…_pool`,
the control `control_scratch`.

The design first had kernels call `plan.scratch<T>(n)`. That would have renamed about 120 call
sites without changing what any of them does, because `PoolScratch` already is the plan's charged
form. So the key went on the door that was really open: the raw pool.

*The meter (built, 2026-12-25).* Every `PoolScratch` is held against the claims made while the
call runs, its own and its steps' (`Plan::last_scratch`, `_native._plan_scratch`). Scratch taken
with no plan is counted apart. `tests/engine/test_scratch_meter.py` runs its cases past the
memory: the linear algebra, the gathers, the structure check, the element-wise, comparison and
reduction kernels, the axis reductions included. Each stays within its claims, beside 1 MiB of
small tiles. Its `KNOWN` list is a ratchet in `tools/layers.json`. A parallel loop whose parts each
hold tiles claims them as a step, as many times over as the threads that run parts at once
(`core::Plan::loop`, the structure check's row blocks). The axis reductions made no plan
until then: 1.5 to 2.9 MB at n = 3000 on 4 threads, and 20 threads' worth on the PC.
The map, zip, scan and gather families' parts do not take `Plan::loop` yet, and need not: at
n = 6000 on disk with 400 MB of room their pool scratch peaks at 0 to 32 MB (`a + s.T`'s
mirror tiles), inside their entry plan's claim of 92 to 462 MB, with nothing over or unplanned
(measured 2026-12-25 on 4 threads; five times that on 20 threads still fits). A family whose
parts grow past that takes it.

*Still open:* large `std::vector` and `new[]` in kernels (the heap, which nothing charges) are a
rule of the syntax-tree checker (§5).

### 2.4 Storage without a plan, and result dtypes: one-maker types, phases 2 and 3

- `ObjectFactory::create_matrix` / `create_vector` take the call's plan (`const core::Plan&`, or
  `core::Plan::outside()` for storage that is the user's). A routine cannot make a result without
  naming the plan it is under. At run time the ledger reports storage of 1 MiB or more placed
  with no governing plan (`PYCAUSET_IO_CHECK`).
- `ResultDType`, which only `promotion::` functions make. The factories take it, not a
  `DataType`. A routine that picks a dtype itself has nothing to pass.

### 2.5 Migration without a flag day

Every key arrives with its legacy list holding every existing user, so the build passes on day
one and nothing has changed. Each move onto the layer deletes a line. The list and the counts
only shrink (§6). This is the compile-time form of the old ratchets, with two differences: a new
file can never join, and nobody can raise it with `--update`.

## 3. The operator table: what each public operation may cost

`include/pycauset/core/Operators.inc`, one row per name the call boundary reports (the progress
label of a public function, method or operator: `core::OperationName`,
`_internal/operation_names.py`). Read by the engine (`ops::find`, `core/Operators.hpp`) and by
Python (`_native._operators()`), so the boundary check, the meter and the tests use one table.

Built (phase 4a):
- **The row**: `ROW(label, tier, reads, routes, exempt)`. `tier` is how closely the cost is held (§4.9);
  `reads` is the read classes the operation's cost may contain beyond `Once` (§4.2); `routes` is the
  shared loops that work its values (below); `exempt` says
  why no measured case is required of it (drawing, a space's geometry). 229 rows: 30 of the core
  tier, 31 with a class, 12 exempt.
- **The default is the strictest, and the only one free to write.** `ROW("x", Rest, Once, Map, "")` needs
  only its routes. A class or an exemption is counted (`tools/layers.json`), and the counts go up only
  with Bror's sign-off (SIGNOFF.md). `Operators.hpp`, where a class is defined, is a guard file.
- **Completeness** (`tests/engine/test_operator_table.py`, itself a guard file): every name the
  package can report has a row, and every row is such a name. `tools/check_layers.py` holds the
  names the engine gives in C++ to rows as well. A new public function fails CI until it has a
  row, so it is under the default from its first commit.
- **The routes, measured** (`tests/engine/test_operation_routes.py`, a guard file). Counting forbidden
  text in the sources cannot stop a one-off: `pc.rms` as a serial C++ loop over single elements and
  `pc.spread` as a Python loop passed every check and all 11,633 engine tests (26 December). So the
  operation is run instead. The shared loops and the BLAS / LAPACK door count the values they are
  handed, by route (`core/WorkCount.hpp`: library, map, zip, reduce, scan, gather, product, order).
  One case per row runs the operation on float64 (or its natural dtype) operands of order 96, nothing
  cached or lazy, and the test requires: the case calls the operation it is filed under (the name at the
  call boundary); the routes that did work are exactly the row's; together they were handed at least a
  triangle of the operand (a token call does not pass); no more than 8 lines of single elements were
  asked for. An operation with no case fails. With the two one-offs planted again, both fail: without a
  case, with a case and a claimed `Reduce`, and as `Unrouted` they raise a count, which waits for Bror.
- **Two words for no route**, both counted and both only going up with the sign-off: `Moves`, the
  operation computes nothing from its operand's values (it makes, copies, stores or names data; 28
  rows), and `Unrouted`, its values are worked by a loop of its own. The `Unrouted` rows are the work list
  (14 on 26 December): argwhere, flatnonzero, nonzero, trace, outer product, triangular solve, natural
  labelling, interval, past, future, is chain, is antichain, relation fraction, Myrheim-Meyer dimension.
- **What the routes do not show**: one case is one dtype and structure, so a loop of its own taken
  for another dtype alone is not seen (the text counts of `check_bypasses.py` still look for it); extra
  work beside a full pass of the shared loop is seen only when it asks for single elements; and that a
  route is the right one, or well made, is a reviewer's question.
- **One operation, one name.** Building the table found that a ufunc called through NumPy
  reported NumPy's spelling (`floor_divide`) beside the Python layer's label (`floor divide`).
  The bindings now give the label (`OperationNamedAsNumpy`).
- **A column has no default.** `ROW` takes every column, so a new one fails the build until each
  row has answered (Adding Shared Layers.md §3).

Next columns (phase 4b), each the lock of a layer that is open in the scorecard: the family the
operation runs through, `out=`, lazy operands, the derived-value cache quantity, the long-run
watch. Each arrives with its probe.

What the table does not say: the class of a route. That is the cost's (`Cost`, with the plan's
redesign, §4.3): a row lists what its operation's cost may contain, and the boundary check holds
the governing plan's class to the row.

## 4. Reads and writes: what "once" means and how it is held

Maintainer question (2026-12-24): "the issue is that we keep reading stuff multiple times we
don't ought to. Will this be fixed by the plan?" The answer has to cover a case the locks above
cannot see. `inv` at n = 54,000 (PR 775, the maintainer's PC) is on the plan in every respect and
still read 7.3 passes where about 3 were expected, because of the plan's own choice. "Uses the
plan" is not "reads once". So the property itself is stated and held, in three links.

### 4.1 The measure and the chain

For one public call, at its outermost boundary: the **device bytes** it reads and writes, and its
peak memory. Not passes per plan, and not per routine: a routine that runs its passes as separate
inner calls, each "reading once", is one call that read many times.

```
measured  <=  predicted  <=  bound
```

| Link | Says | Held by | When |
|---|---|---|---|
| measured <= predicted | the routine does what its cost said (slack: alignment only, 0.15 of a pass and at most 16 MiB, never a whole pass) | the ledger at every call's end, in every suite; the memory-capped meter in CI on real device bytes; the PC scorecard at full size | run time |
| predicted <= bound | the plan's choice is as good as the operation's class allows | the plan's preview over a grid of real sizes, rooms and thread counts (§4.4) | CI, no data read |
| bound | what the operation ought to cost | the registry's read class (§4.2) | review, the maintainer's label |

Each link alone leaves a hole. Without the first a cost can lie. Without the second the plan can
choose badly and predict it honestly (that `inv`). Without the third a routine can declare
whatever it happens to do.

**The default needs no declaration.** A call that says nothing is class `once`: every operand
read once through the cheapest exact form the value has (§4.8: its class, a kept recipe, a cached
answer, and only then its stored bytes), its result written once, nothing read back, no temporary
file, scratch within its claim.
The budget is in total bytes, so a temporary that is written and read back (the factor above was
one, not an input) and a result read back for its checksum count against it.

### 4.2 More than once: a class with a formula, not a number

Some algorithms cannot read once past the memory. The honest figure is not a constant: an LU that
needs about two passes when the matrix is about the size of the room needs more as the matrix
grows, in proportion to (bytes that must be held together) / room. A constant declared today is
wrong at the next size. So an operation declares a **class**, and the class owns one formula:

| Class | Operations | Bound, in sweeps of what does not fit |
|---|---|---|
| `once` | element-wise, reductions, scans, conversions, gathers, saves, checks | 1 |
| `product` | products of two stored operands | 1 while one of the three fits beside the work; past that, one sweep of the other two per room-sized part of the smallest |
| `factor` | factorizations, and solves and inverses by one | the operand once; the factor never read from the device while it fits, else once per room-sized group of what it is applied to; the result once |
| `iterative` | Krylov and power iterations | the operand resident if it fits (then once); else one sweep per block of applications, and the applications are counted by the ledger, not reported by the routine |

The formulas above are the draft; their constants are fixed with the plan's owner from the
preview at n = 54,000 and are the maintainer's to approve.

**Built** (`core/ReadBound.hpp`, `ops::bound(reads, sizes, room)`, exported as `_native._bound`;
its shape pinned by `tests/engine/test_read_bound.py`). Two places where writing it out made the
draft tighter, each argued in `ReadBound.cpp`:
- `product`: past the room only **one** of the other two is swept per part of the smallest, and
  never the result (parts of A's rows sweep B; parts of B's columns sweep A; parts of C sweep the
  smaller of A and B). A route that reads its partial sums back is past the bound.
- `factor`: making a factor past the room is stated (each room-sized slab written once, reading
  the slabs left of it once, the interchanges applied to the left part once at the end), then one
  read of it per room-sized group of what it is applied to.
The only allowance is the page a write in column groups dirties at each group's edge in every
row; the measured side's alignment slack stays the ledger's. `iterative` takes its number of
blocks of applications as an input (the ledger's count at run time, the plan's forecast in the
preview).

What keeps this from being the loophole:
- The set of classes is closed and lives in core beside the plan (one function,
  `bound(class, sizes, room)`), with the argument for each bound in its comment. A new class is
  a guard-file change.
- `once` is the default and takes nothing. Every other row is listed in the scorecard and counted:
  the count goes up only with Bror's sign-off (SIGNOFF.md), which is the maintainer's.
- A class is held from both sides. A route's formula (`Route::passes_at`) above its class's bound
  fails the preview; a routine reading above its route's formula fails the ledger. A generous
  declaration has nowhere to sit.
- The meter's snapshot of every cell's measured bytes only shrinks. A change that stays inside
  its class and still reads more than before fails.
- The known breaches (`KNOWN`: today 12 of the 16 multi-pass routines of PR 775, the 219
  re-reading cells) are a list that only shrinks, under the same rule as the legacy lists (§6).

### 4.3 The plan decides by predicted device bytes (the missing piece)

What the plan does today (`src/core/MemoryPlan.cpp`), and why `inv` went wrong:

1. It takes its first route, the RAM route, whenever that route's work and the result fit, without
   comparing reads. Passes are compared only among the other routes.
2. `Route::passes` is one figure for "the operands". A temporary the call makes and sweeps (the
   factor) and the result are not in it.
3. Residency is first come, first kept: operands in the order they were declared. The claim
   holds the result first and the temporaries only when all of it fits, so the result took the
   room and the factor went to a file.
4. A nested step (the solve inside the inverse) plans for itself with what is left of its
   caller's claim. The caller's cost does not contain it.

PR 775's follow-up adds a flag (`Route::temps_in_ram`: the RAM route only while the temporaries fit
beside the result). That fixes this case and is one more special rule. The general form, which
this note asks of the plan's owner:

- **A cost lists every storage the call touches**, operands, temporaries and the result alike,
  each with its bytes and its sweeps as a function of the working memory.
- **The plan minimizes predicted device bytes** over every candidate, the RAM route included:
  the route, the working memory and what stays resident. Kept storage costs its load (an operand
  not in memory) or its one final write (a result). Streamed storage costs its bytes times its
  sweeps.
- **What is swept most stays in memory; what is written once goes to disk first.** That is the
  whole residency rule (the saving per byte kept is the sweeps it avoids), and it holds for a
  part of a storage too (ONE_PASS.md D3's resident share). For the inverse it keeps the factor and
  streams the result: the opposite of what ran. The multi-pass work confirms it is possible at
  n = 54,000: the operand read about once, the factor never read from the device, the result
  written about 1.6 times its size (a column block of a row-major result dirties two pages of
  every row), against 3 passes with the flag. It is the candidate the flag never considers, and
  the flag is deleted when this lands.
- **Costs compose.** An entry that runs other entries (inverse = factor, then solve) declares them
  as steps of its own cost, with the storage they share. A nested plan takes its step's share
  from the governing plan. It does not decide again ("a call never re-decides halfway", E4, is
  already the rule for residency). Under the I/O check a nested plan that is no declared step is
  a breach, on a list that only shrinks.
- **One record of the decision**: the route, each storage's place, the groups, the predicted read
  and written bytes. The ledger compares against it, the log prints it, the preview returns it.

Routines then have nothing left to choose: `Residency` and a group size come only from the plan
(one-maker values, §2.4; `placement_questions` and `fit_questions` of `check_memory.py` go to
zero), bytes only from the reader (§2.2), scratch only from the claim (§2.3).

### 4.4 Scale: the preview, and every regime measured

CI cannot run n = 54,000, and the plan's choices change with the ratio of sizes to room and with
the thread count (the structure check's scratch was per thread: 40 GB on 20 threads). The `inv`
regime (the result fits, the factor does not fit beside it) had never been run in a test.

- **Preview.** `Plan::preview(cost, room, threads)` is the plan's decision as a pure function, and
  the constructor is that function at the budget's figures. In preview mode a public call runs to
  its governing plan, records the decision and unwinds, so any call can be previewed with no code
  of its own. Operands are sparse files of real size: nothing is read. A read before the plan
  (a check walking the data) is itself a breach.
- **The grid test** runs the preview for every registry row over real sizes (to n = 10^6 for the
  bit classes, 54,000 and beyond for dense), rooms and thread counts, and holds
  predicted <= bound and predicted peak <= room. This is the link that would have failed on
  that `inv` before anything ran.
  *Built* (`tests/engine/test_plan_grid.py`): inverse, linear solve, LU and the product at
  n = 8,000 and 20,000 over rooms of 0.3 to 8 matrices, the bound from `ops::bound` with the
  call's working memory beside what it holds. First run (2026-12-25): 47 of 57 cells under their
  bound; 10 on its strict `KNOWN` list with two causes (the slab LU reads A's column slabs out of
  a row-major file, 1.25 to 1.6 passes and growing with n; the product reads 3 passes at any room
  below one operand). n = 54,000 waits for preview operands that skip the disk check.
- **Regime coverage.** A decision has a signature (route, each storage's place, groups: one, few,
  many). Every signature the grid reaches must be one the meter has measured at small scale, by a
  room and slab size chosen to reproduce it. An unmeasured regime fails with the case to add. So
  the first link is proven in every regime the second link reasons about.
- **The same figures on both systems.** With every read explicit (§2.2), the ledger's counts are
  the same on Linux and Windows by construction, and the snapshot is one file for both. The PC
  scorecard records the measured bytes of every class other than `once` beside the preview's
  prediction for that machine; a mismatch is a catalog bug in the cost.

### 4.5 What catches what

| What goes wrong | Caught by |
|---|---|
| a kernel reads the mapping itself | the read key (does not compile); the meter's device bytes |
| a routine sweeps its operand in a loop of inner calls | the boundary total against the governing plan's prediction |
| a temporary or the result is written, then read back | the total-bytes budget (default: nothing read back) |
| a check re-verifies what the class guarantees | the same budget: a check is part of its call |
| scratch outside the plan pushes the machine into paging | the scratch key; the meter's peak memory |
| the reader falls back to the mapping when its buffers find no room | a counted breach now; the end state is the buffers in the claim's floor, so no fallback exists (agreed with the reader's owner) |
| the plan keeps the wrong thing in memory | predicted <= bound on the grid |
| a cost promises less than the routine does | measured <= predicted |
| a routine declares a generous class | the label; the class's bound from both sides |
| a regime only real sizes reach | the grid and regime coverage; the PC scorecard |
| a new operation | `once` from its first commit: the registry's completeness test feeds the meter |
| the snapshot, `KNOWN` or the registry is loosened | guard files and only-down counts (§6) |

### 4.6 Owners (agreed with both threads, 2026-12-25)

| Piece | Owner |
|---|---|
| keys (write: built; read; scratch), one-maker values, the registry and its read classes, the guards over `KNOWN` / the snapshot / the registry, the grid and regime-coverage tests | this work |
| the one read path, the ledger, the boundary check, the memory-capped meter and its snapshot | "Find why reads and writes repeat, part 3" |
| the cost's storages and sweeps, the choice by predicted bytes, composition, the decision record, `Plan::preview` | a fresh thread from the multi-pass work's handoff (project files `handoff/multipass-plan-handoff-1.md`); its `temps_in_ram` is the special case |
| measured against predicted at full size | the PC scorecard |

### 4.7 Limits

- The property is per call. Two calls that each read A read it twice, unless the derived-value
  cache holds the first answer.
- Going around the reader cannot compile. Reading once is held by measurement, which is as
  strong as its coverage: every operation in every regime the plan can reach. That is what §4.4
  is for; it narrows the gap to a wrong cost formula that small and full scale agree on by
  accident, which the PC scorecard then shows.
- An iterative method over an operand that does not fit reads it once per block of applications.
  No plan removes that. A cheaper form of the operand does (ONE_PASS.md D4).
- Nothing of this section is merged yet: the ledger (PR 778) and the multi-pass work (PR 775)
  are open, the meter, the registry, the read key and the preview are not built.

### 4.8 The cheapest form: what the Christmas miracle teaches

The Christmas miracle (24 December 2026, the maintainer's PC, n = 1,000,000, 2D sprinkle): `eigvals_skew(c.pauli_jordan(), 10)`
went from 4 h 13 min and 7.8 TB read to 13.9 s and no bytes read. After `save(C)` it is still
28 min and 1.3 TB until PR 779 lands. Three causes, checked against PR 776, PR 779 and
VALIDATION.md:

1. **A check read what the class already knew** (3 h 45 min). `require_skew` asked the shared
   `has_exact_structure` without `by_class`, so the property that `C - C^T` has by construction was
   verified element by element, the bits were built to do it, and 2 GB of scratch per thread sat
   outside the plan. The shared check had the free answer and gave it only to callers that passed
   a flag. PR 776 makes it the answer for every caller.
2. **Materializing dropped the cheaper form** (28 min). `save(C)` built the bits, and
   `MemoryMapper::take_produced` dropped the recipe: the points and their chart. Every later product
   streamed a 62.5 GB file where a sweep over coordinates takes 0.1 s. PR 779 keeps the relation
   in the storage's derived-value cache (`LazyRecipe::realized`), dropped by a write.
3. **Nothing measured either**, so both shipped.

How the 4 h 13 min split between the first two at n = 10^6 is **not settled**: commit `7fff5ea0`
reads the same log as the solve ending at 3 h 45 min, catalogue 854 blames the products, and the
measurement that puts 93% of the bytes in the check (VALIDATION.md) is at n = 60,000. Both PRs
removed work, so the result and the rules below stand; the times in brackets wait for one
instrumented run (the ledger around `has_exact_structure`, after `save(C)`).

The lesson for §4: "read once" was the wrong floor here. A check that reads the operand once and
a product that streams the bits once per application both read "once" by their own plan. The
right floor was zero, because a cheaper exact form of the value existed. So:

- **Every value has forms**, from cheapest to dearest: what its class says (structure, dtype:
  an integer is finite), a derived answer kept in the cache, a recipe (points and a chart, the
  factors of a `kron` or an outer product, a generator, a compact source such as bits behind a
  float copy), its stored bytes. The first four exist today as four mechanisms (the class
  questions, the derived-value cache, the lazy recipes, the order layer's representations).
- **A question is answered by the cheapest form that gives the same bits.** That limit matters:
  a float product re-associated through its factors is not the same bits and is not a form
  (values never depend on the plan). The exact domains qualify: structure facts, cached answers,
  the order layer, integers and bits, element-wise recipes read in the stored order.
- **A form is dropped only by a write to the value**, in one place. Materializing adds a form.
- **An ability of a shared layer is never opt-in.** `by_class` (the free answer, for callers that
  asked) and `realized` (keeping the recipe, for recipes that override it) are the same slip: the
  layer learned something and only the callers that knew used it. A layer's cheapest answer is
  what every caller gets; a question a subclass must answer has no default
  (Adding Shared Layers.md §3).
- **A check is part of its call**: counted in the call's bytes, never the cause of a build its
  operation does not need, and what it had to read is kept (a "finite" answer is a derived
  value, or measured by the sink in the pass that writes the bytes), so it is read once per value
  and not once per call.

**Three relations the meter holds for every operation.** They need no table and no bound, only
two measured runs of the same call, so they cover analogues nobody has thought of:

| Relation | Would have failed on | Analogues it covers |
|---|---|---|
| **Materializing never raises a later call's bytes.** The call on a value before and after it is built, saved, loaded or realized | cause 2: after `save(C)`, 13 passes of the bits against 0 | a realized `kron` or outer product, a dense copy of a triangle or a symmetric matrix, a float copy of bits, a generator's result written out, a lazy result realized by `out=` |
| **A more specific class never costs more than the general one** for the same values | cause 1: the closure cost more to check than a dense matrix | structure checks, `det` / `inv` / `solve` of triangular and diagonal classes, reductions over a symmetric half, conversions between packed classes |
| **A question asked twice of an unchanged value reads nothing the second time**, for derived quantities and checks | cause 1 on every later call | symmetry and nan checks before `eigh` / `eigvals_skew` / `cholesky` on stored matrices, norms, ranks, determinants, top-k answers |

**How each link of the scheme would have stopped this run**, had it existed:

| What happened | Stopped by |
|---|---|
| the check read the bits element by element | the read key: bytes only through the reader, where the ledger counts them (§2.2) |
| 7.8 TB read where the cheapest form predicts 0 | measured <= predicted at the call's boundary (§4.1); the sweep runs the causal sets |
| the bits were built only for the check | the default budget: no temporary (§4.1) |
| 2 GB of scratch per thread, 40 GB on 20 threads | the scratch key (§2.3); the preview at n = 10^6 and 20 threads: peak above the room (§4.4) |
| the free answer was behind a flag | no opt-in abilities; the second relation |
| the recipe was dropped by the build | the first relation, at small n in CI; dropping a form outside the write path does not compile (a key, with the registry) |

Asked of the owners: the three relations go into the meter (the reader's thread); `realized`
becomes a question every recipe answers, with no default (the order layer's PR 779); the plan's
candidates include a value's forms, costed in predicted device bytes (the plan's thread).

### 4.9 One cost per call: bytes, memory and work

The maintainer's reading (2026-12-25): the linear algebra is strong, and it keeps breaking in
memory management. It is right, and it has two causes, one under the other.

1. **A stored matrix is a mapping and a kernel takes a pointer.** A kernel written for memory is
   then an I/O pattern nobody chose: the order it touches elements in is the order the device is
   read in. It compiles, gives the right values and is slow only past RAM, where no test runs.
   The keys of §2 remove the pointer.
2. **Every routine decides its own expensive work**, nothing predicts it and nothing measures it
   at real size. In the tree today: 36 files make a plan, and a cost is written in 13 places
   in 9 files outside the plan's own; the plan takes its first route where that fits, without
   comparing (§4.3); and beside the plan's cost there
   are five more estimates of the same work, none checked against another: the progress line's
   (`cpu::WorkEstimate`: a flop count for 12 kinds of LAPACK call and a learned rate, blind to
   the device), a solver's own forecast (`core::report_work`), the BLAS turn's threshold, the
   bindings' element thresholds (GIL, watch), and the block solver's rule for when to solve its
   projected problem.

The second cause is wider than the device. The block eigenvalue solver takes its Ritz step after
every expansion at n = 10^6 (the vectors `V Y`, `W Y`: about 2 n c k flops for a basis of c, and
the projected problem's c^3), and the expansions grow with k: about n k^3 / w in all, in memory,
with no byte read. A meter of bytes is blind to it. It is also **not a memory fault**, and is
counted apart (the look-back's class of uncosted work: 89 entries), or the memory count is
inflated and the algorithmic hot spots are missed. One model covers both because the decisions
trade one for the other (the solver's stride trades flops for memory; so does a resident share).
So the chain of §4.1 holds for three quantities, not one:

| Quantity | Predicted by | Measured by | A gate in CI |
|---|---|---|---|
| device bytes read and written | the route's storages and sweeps (§4.3) | the ledger | yes |
| peak memory | the plan's claim | the pool's and the process's high-water mark | yes |
| work units | the route's formula (m n k for a product, n^3 for a factorization, elements for a family) | counted where the work is handed out: the BLAS / LAPACK wrapper and the families' tiles | yes |
| seconds | work / rate + bytes / device speed, the rates learned on the machine | the clock | **no** |

Seconds are derived, never gated: they differ by machine and by load, and a predicted time warns
("predicted 3 h: k = 300 costs n k^3") and ranks routes that give the same bits. The three counts are exact,
so the same test passes on any runner, and a **complexity gate** works at CI scale: the counted
work at two sizes against the declared formula catches a term of the wrong order (a c^3 per step
where c per step was declared) long before a clock would.

**One model.** `Cost` gains each route's work; `WorkEstimate`'s formulas become the counter and
its learned rates the conversion to seconds; the turn's and the bindings' thresholds read the
governing plan's work. The decision record of §4.3 then says, before the call starts, what it
will read, write, hold and compute. **The progress line reads that record**: the total is the
prediction, the part done is the counts so far, the time left is what remains over the learned
rates. `report_work` stays as the way an iterative solver corrects its forecast (the number of
iterations is not known beforehand), in the cost's units. There is no second estimate to drift.

**Two tiers** (the table's `tier` column, built). Exact everywhere is neither possible nor
needed. `Core` is the 30 operations everything hinges on: the products (matrix product,
matrix-vector, vector-matrix, dot product), the solves (inverse, linear and triangular solve,
determinant, log-determinant, LU, Cholesky, `compute k`), the eigenvalues (all five labels), the
causal set's own (causal set, causal matrix, sprinkle, build, Pauli-Jordan matrix, links, interval
abundances, relation fraction, longest chain, layers, Myrheim-Meyer dimension) and save and load.
A core row:
- has its cost declared in all three quantities, as a formula of the sizes, the dtype, the
  structure and the room;
- has every form the structure offers among the plan's candidates (a bit-packed or triangular
  operand, a class fact, a recipe: §4.8), so the cheap route is found by cost and not by a
  special case someone remembered;
- is measured at real size on the reference machine in each regime the plan can reach, and the
  measurement kept beside the prediction in the scorecard: bytes within the slack of §4.1, memory
  under the claim, work within the formula, and the time left within a stated factor once a
  tenth of the run is done;
- is never exempt and never on the meter's list of known breaches.
The set only grows (`floors` in `tools/layers.json`; leaving it needs Bror's sign-off). `Rest`
keeps the default contract of its read class, at CI scale.

**How this section is tested.** Design made tonight was wrong three times when measured, so this
one is held to evidence before more is built on it. (1) The catalogue of past memory faults
(the look-back, project files `analysis/memory-faults-history/`): each fault is put against the
link that would have caught it and the size at which it would; a fault no link catches is a hole
here and is fixed first. (2) One core operation end to end on the reference machine before the
model is spread: the inverse at n = 54,000 and the largest 300 eigenvalues, predicted against
measured in all three quantities. (3) Then the other core rows.

Limits: work units are a model (cache behaviour, thread scaling and what BLAS does inside a call
are not in them), so the time left is an estimate and the gates are on the counts.

**Built** (2026-12-25): the tier column; the **work counter** (`core/WorkCount.hpp`,
`_native._work_counted`): every BLAS / LAPACK call counts its multiply-adds by one formula per
routine (`blas::cost` in `Blas.hpp`), and the library's own names live in `blas::raw`, so a kernel
that calls around the count does not compile (five did; they now call `blas::`). That held only
for an unqualified name: `blas::` reaches `blas::raw` by a using-directive, so `blas::cblas_dgemm`
compiled anywhere. `tools/check_layers.py` closes it: the library's own names (`cblas_*`,
`LAPACKE_*`, `blas::raw`, a using-directive or alias of `raw`) appear only in the door's files
(`BLAS_DOOR`: Blas.hpp, BlasFunctions.def, the rate calibration in WorkEstimate.cpp, the nan-check
switch in CpuLinalg.cpp). The counter, the class bound and their tests are guard files. The progress
line's first estimate of a blocking call is that same formula (`WorkEstimate`'s factors rescaled),
so there is one count, not two. The block eigensolver counts its Eigen products and projected
problems too. Measured on the counter: a product is m n k exactly, `inv` 4 n^3 / 3, `eigvalsh`
2 n^3 / 3; the skew top-k solver's own arithmetic is linear in n and about k^2 (k 80 -> 160 at
n = 20,000: x4.5), not k^3. The complexity gate (`tests/engine/test_work_count.py`) holds the
solves to n^3 and the skew solver to n k^2 at CI scale.

**Built** (2026-12-25, later): the engine's own work, as the counter's second kind (`kernels`;
`_native._work_counted("library" | "kernels" | "")`; since 26 December by shared route, §3), each piece of arithmetic counted once, where
it is done. The families count the values their loop walks (`pattern::count_loop`: map, zip and
its n-ary form, scan, reduce with its row and column lines, and every gather through
`gather_plan`). The operator applications that reach no library count by their route in the one
function every order-layer product goes through (`lanes_product`: a lane of each stored pair per
direction, the edges' lists, or the dominance chart's sweeps at n log n), in the bit counts
(`count_product`) and in the packed and half-precision matrix-vector kernels; a stored float
operator's applications are BLAS calls and count there. So an iterative eigensolver's
applications are counted whatever its operator. Measured: a 2D Pauli-Jordan operator's
application is its sweeps (n 3000 -> 6000: x2.12), and at n = 3000 its applications for k = 40
are 14.7 M units against the solver's own 491 M: the solver's dense arithmetic, not its operator,
is the cost (the Christmas miracle's remaining time). The engine's own product kernels count
their terms too (the 128-bit integer loop m n k, the triangular rows n^3 / 6, bit x dense and bit
x bit m n k, the path counts n (n - 1) (n - 2) / 6), so every dense product counts at least its
m n k whichever kernel takes it. Still uncounted: the integer and diagonal matrix-vector routes,
the order families other than the products and path counts (ranks, links, intervals,
restriction, closure), and the rest of Eigen.

### 4.10 Tested against the record: the third this design did not cover

The look-back of 2026-12-25 (project files `analysis/memory-faults-history/`) classed the
catalogue's 156 memory entries of 18 to 24 December by the decision that was wrong, and found 80
more resource faults in the earlier catalogue filed as speed or dtype bugs. Held against §1-§4.9:

| Class (entries of the week) | Caught by | State |
|---|---|---|
| passes decided locally (15), temporaries written whole (15), a result placed late or written twice (9) | the chain of §4.1, the read classes, the plan before the work | the meter and the choice are not built |
| access against the storage's layout (29) | the read key and the one reader | not built (the reader is in rewrite) |
| a cheaper form dropped (9) | §4.8 | `realized` built |
| writes outside the sink (4) | the write key | **built** |
| memory outside any budget (9) | the scratch key; the memory link of §4.9 | not built |
| **wrong memory figures and refusals (23), residency (8), page behaviour that differs by OS (18), copy-on-write (2)** | **nothing above** | **a hole** |
| storage correctness (9), measurement blind spots (6) | not a layer's matter. The counts of §4.9 do not depend on the disk's health; the real-size runs do, and need a protocol | |

A third of the week's memory faults (51 of 156) lies outside everything above. It holds the
class that two reviews called removed and that then had its largest day (the figures: 12 entries
on 12-23, when tight limits were first tested). Seven fixes went to one formula, "what is free",
each to one of its terms.

**Its cause: past RAM the engine computes in memory it does not own.** A stored matrix is a
mapping, so the working set is the operating system's page cache. Which pages stay, when dirty
ones are written and what is read ahead, the pager decides. The engine learns what happened from
counters that differ by OS and container (`MemoryGovernor`), derives five figures of room from
them (`MemoryBudget`: `room`, `machine_room`, `room_for_files`, `room_giving_back_files`,
`room_for_held`), and steers with hints and a background writer (`WriteBehind`, `keep_resident`,
`give_back`). Two deciders for one resource, one of them seen only through its counters. The
record's chains are the forms this takes: one figure counted twice (a dozen PRs), the
write-behind writing out or pausing what a kernel was using (four times, one a freeze),
the keep rule re-reading a resident file 2,000 times (reverted), a mapped write on a full volume
killing the process, 25 PRs for Windows' differences. Database engines met the same faults and
left the mapping for a buffer pool of their own (Crotty, Leis and Pavlo, "Are You Sure You Want
to Use MMAP in Your Database Management System?", CIDR 2022).

**The rule that closes it: past RAM, the engine computes only in memory it allocated.** Data
moves between the device and buffers under the plan's claim, by explicit reads and writes (the
reader, the sink). Then:
- "what is free" is the limit less the engine's own claims: arithmetic on one ledger, with
  nothing to count twice. An OS counter answers one question, how much the machine gives the
  process, in one place;
- residency is the plan's decision, carried out by holding or freeing a buffer. No hint the OS
  may ignore, and no background writer racing a kernel;
- Linux and Windows differ in the read and the write call, and nowhere else.
In RAM nothing changes: a value that fits is held whole, and the same kernels run on it.

Three tests hold it, on Linux and on Windows runners both (a Linux-only meter passes every
Windows chain of the record):
- **Room is conserved.** Holding a value of B bytes lowers the room by B once, whether it is
  mapped, loaded or resident; a call that ends gives back what it took; a deleted value returns
  its bytes. Run under a known limit (a cgroup, a job object). These are the invariants each of
  the dozen figure fixes restored for one term.
- **The ledger equals the device.** Per call, the bytes the engine asked for against the
  process's and the device's own counters. Zero fill below a file's valid length, a page-in
  through a mapping, a deleted file's dirty pages written and a copy-on-write commit are the
  OS's bytes: the ledger cannot see them, the difference does. With explicit reads and writes
  only, the two agree by construction and the test says so.
- **Nothing acts on a call's memory but its plan.** Until the write-behind and the keep rules
  are gone, each is a row with a bound: what it may write out, pause or release during a call
  (never a range the governing plan holds).

This is a third redesign beside the two of §7b, and mostly a deletion (the governor's readings,
the budget's figures and the write-behind are about 1,900 lines of core, their hints are called
from 27 files). **It is a hypothesis until measured.** The record also holds explicit reads
slower than the mapping for column bands (12-22), reads without read-around at a third of the
disk's speed (PR 212), and a product that writes once and is 1.5 to 1.9 times slower on the
reference machine (PR 720). So the order is: one core operation, the inverse past RAM, on owned
buffers only, end to end, its bytes, memory and work predicted and then measured on the reference
machine. Its mapped route is deleted when the owned one runs at the disk's speed, and not before.
Then the other core rows. The mapping past RAM goes when the legacy lists are empty.

## 5. What has no accessor: counts now, a syntax-tree checker later (phase 5)

**Built (2026-12-26, Bror: a block on every open layer before any is cleaned up).**
`tools/check_bypasses.py` holds one table of rules, one per way around a layer that no key can lock:
a plan or a cost of a routine's own, a result it makes itself, a dtype written out, bit words by
hand, a parallel loop or a value reader outside the families, a thread, a heap block that grows with
the matrix, a cache outside the derived-value cache, a BLAS call Ctrl-C cannot stop, NumPy behind a
call, and the rest. Each is counted per file in `tools/bypass_ratchet.json`. A new place fails, and
raising a count waits for Bror's sign-off. Each rule carries a planted bypass that it must count and a
control through the layer that it must not, tried on every run. `check_layers.py` runs it and refuses
a layer that has open locks only.

**What they would have caught.** Replayed over the last 60 merges into r2 (26 December, 5625163a): 33
changed the engine or the package, and 15 of those added at least one new place that goes around a layer.
Each would have been red, then waited for Bror if declared.

**What the counts are not.** They hold the places that exist and say nothing about which are right:
sorting them is the clean-up that comes next, layer by layer. They read text, so a new helper that hides an
ingredient behind another name is seen once, where the helper is written, and not where it is called.
They cannot see what only shows at run time: a call that runs another route than its plan chose, and a
long serial loop that never looks for Ctrl-C. Those two locks stay open (`plan.entry`, `run.long`).

**Bits and bytes.** Whether a result is stored as bits or bytes follows from its dtype (`BIT`), so that
choice is held by `dtype.promotion`. Working on packed bits by hand had no layer of its own: it is
`bits.words` now.

**The stronger form, still to come:**

`tools/check_layers.py` grows rules over libclang (the real compile flags of
`compile_commands.json`), so another spelling or a macro cannot slip past:
- no `dynamic_cast` / `typeid` / `switch` on `DataType` or `Structure` outside the dispatch files;
- no static or member container that keeps results outside `DerivedCache.hpp`;
- no `new[]` / sized `std::vector` in a kernel's parallel body;
- no level-3 BLAS or LAPACK call outside `cpu::blocking` or a `BlasTurn`;
- no cast that drops `const` from a storage pointer (C-style casts included).
Python gets the same with `ast`: operands through `_import_operand`, warnings through the
package's `warn`, no NumPy computation behind a PyCauset call.
It takes over the regex counts of `check_dispatch.py` and `check_memory.py` as each reaches zero.

## 6. Guarding the guards

- **Planted cases** (`cmake/enforcement/`, compiled by the configure step of every build on
  every system): each violation goes past a lock and must not compile; each control must. A pair
  compiles the same statement from a granted and an ungranted path under a mock root
  (`cmake/enforcement/root/`), so a violation cannot fail for another reason than its key. If a
  lock is weakened, its violation compiles and the configure fails.
- **The table of locks** (`tools/layers.json`): for every layer of the engine map, what going
  around it looks like and what stops it. `check_layers.py` holds it to the code and writes the
  scorecard below.
- **The guard files** (`GUARDS` in `tools/check_layers.py`): the keys, the planted cases, the
  table, the checks, their workflows. A PR that changes one carries `layer-guards`.
- **Only down, unless Bror signs off:** a file joining a legacy list, a bypass count rising in
  total (a ratchet's count, or the entries of a hand-kept list of allowed breaches: the meter's
  `KNOWN` and `DECLARED`), a layer added with an open lock, a lock opened or removed: each is a
  declared exception (`tools/check_pr_rules.py --only signoff`). Its PR is neither red nor green.
  The required status "Bror's sign-off" stays yellow until Bror signs it off in a review at its head commit
  (SIGNOFF.md).
- **The check runs the base branch's tools:** `.github/workflows/layer-guards.yml` checks out the
  base branch's copy of the tools and reads the PR as data. It runs on `pull_request`. GitHub now
  runs `pull_request_target` from the default branch (main) and blocks it in public repositories,
  so until 25 Dec 2026 "Layer guards" had never run at all. The workflow file is therefore the PR's
  own copy. Changing it changes a guard file, which the base tools report. The stronger form is
  that file on main with `pull_request_target` allowed for it.
- **Both sign-offs are the maintainer's** (the `layer-guards` label; the approval of SIGNOFF.md). Every use of the label is written to the issue "Layer guards: labels
  used". The label counts only when he set it by hand:
  threads act under his account, but through the Claude GitHub App, which GitHub records in the
  label's event (`performed_via_github_app`; `check_pr_rules.by_hand`). A label set with a token of his
  own, from his own machine, looks like his hand: that is left to the rule and the log.
- Still to ask of the maintainer: make "R2 rules" and "Layer guards" required status checks on
  the branch, so GitHub itself refuses a merge while either is red.

## 7. Phases

| Phase | What | State |
|---|---|---|
| 1 | `key::Raw` on writable storage; planted cases; the table of locks and its checks; the guards' rules; the protocol | **built** |
| 1b | the read key (§2.2) | the storages' read pointers **built**; the layout with phase C |
| 1c | the scratch key (§2.3) | the key on the pool's raw blocks and the meter **built**; the heap with §5 |
| 2 | the factories take the call's plan (§2.4) | next |
| 3 | `ResultDType` (§2.4) | with the dtype table |
| 4a | the operator table with read classes, exported, its completeness test and counts (§3) | **built** |
| 4b' | the routes column, measured: every operation runs through the shared loops its row names (§3) | **built** |
| 4 | the meter reading the table; the next columns (§3, §4.1, §4.2) | with the meter's owner |
| 4b | the plan decides by predicted device bytes; costs compose; `Plan::preview` (§4.3) | asked of the plan's owner |
| 4c | the grid and regime-coverage tests (§4.4) | the class bound **built**; the grid after 4 and 4b |
| 4d | work in the cost and counted; the complexity gate; the progress line from the decision record; the core tier measured at real size (§4.9) | the tier column, the counter at the BLAS / LAPACK door and a first complexity gate **built**; the rest with the plan's owner, after the look-back's catalogue |
| 4e | memory past RAM owned by the engine: one core operation on owned buffers, measured; then the figures, the write-behind and the hints go (§4.10) | to be proven first |
| 5 | the syntax-tree checker and the Python rules (§5) | |

Each phase moves the routines it touches onto the layer in the same PR where that is small, and
otherwise leaves them on the legacy list, so the list is the live record of what is left.

## 7b. Scope: adoption, a contract change or a rewrite

The maintainer (2026-12-25): a fundamental rewrite is on the table if the evidence calls for it,
and that is permission, not a preference. The evidence, piece by piece:

| Piece | Size | Verdict | Why |
|---|---|---|---|
| The kernels' mathematics (`src/math`, `src/compute`, `src/order`) | about 34,000 of the engine's 62,800 lines | **keep** | The faults found are about who decides and who measures I/O, not about values. The atlas checks every operation x dtype x structure x view against NumPy; that is the asset a rewrite would put at risk for nothing |
| How kernels get their bytes (the reader, the writer, the read route, the value reader) | about 2,200 lines, used by about 10 family files; 200 raw read sites, 162 raw writes | **rewrite the layer, then adopt** | 1,974 of 2,788 cells went around it: the layer was the exception. Under way in "Find why reads and writes repeat, part 3" (its first step: 1,974 to 864 cells) |
| The plan's contract (`Cost`, `Route`, the choice, residency) | 407 lines; a cost written in 13 places in 9 files; 36 files that make a plan | **redesign the contract** | One `passes` figure, a preferred first route, first-come residency and eight special flags cannot express "keep what is swept most". Each real-scale failure added a flag (§4.3) |
| A value's forms (class, recipe, cache, the order layer's representations) | four mechanisms | **a contract over them, not a merge** | The hook exists (`LazyRecipe::realized`, the derived-value cache). What was missing is the rule and its measurement (§4.8). Merging the four would be a rewrite with no measured gain |
| Checks and validations | a few files | **a contract change** | steps of their call, answered by the class, kept |
| Who owns memory past RAM (`MemoryGovernor`, `MemoryBudget`'s figures, `WriteBehind`, the residency hints) | about 1,900 lines of core, called from 27 files | **replace, after one measured proof** | A third of the week's memory faults (§4.10). With owned buffers most of it is deleted, not rewritten |
| The enforcement (keys, registry, meter, preview) | new | **build** | |

So: no rewrite of the engine. Three deep, contained redesigns (the access layer, the plan's
contract and the ownership of memory past RAM, together about 7% of the lines), and everything else is adoption that the locks force
and the scorecard counts. The reason is in the measurements: one central change moves hundreds of
cells (the band walk: 1,110 cells; one plan change: `inv` from 95 passes to 7; a 22-line change
to one shared check: 4 h 13 min to 14 s). That is what a contract problem looks like. A kernel
problem would need hundreds of changes for the same effect.

What would change this verdict: the legacy lists. Each file on a key's list leaves it when its
kernel takes its bytes from the reader or the sink. If the lists stop shrinking because a kernel
cannot be written over bands and tiles (a routine that needs the whole matrix behind one
pointer), then the kernel interface itself is wrong and is rewritten: for those kernels, and on
that evidence.

## 8. The scorecard

Every shared layer, how it is locked and what is left. Generated: `python tools/check_layers.py --update`.

<!-- layers:scorecard:begin (generated by tools/check_layers.py --update; do not edit) -->
31 shared layers: 3 locked by a key, 35 by a ratchet, 3 trackers, 2 with nothing to block, **2 locks still open**.

| layer | what it is | going around it | stopped by | left |
|---|---|---|---|---|
| `dtype.promotion` | result and compute dtypes (core/PromotionResolver) | a routine decides its result or compute dtype itself: a DataType written out as a value outside the resolver | ratchet: counted, only goes down. Next: phase 3: a ResultDType only the resolver makes, taken by the factories; the rules are being moved into one table first (thread: Move result dtype rules into one table) | dtype_named 166 |
| `dtype.dispatch` | runtime dtype and class to a C++ type (core/DTypeDispatch, core/ClassQuestions) | a hand-written dtype switch, class question or compile-time type branch | ratchet: counted, only goes down | dtype_switches 0, class_questions 0, type_branches 12, class_named 197, dtype_tests 421 |
| `dtype.bounds` | integer results widened by value range (math/ValueBounds) | an integer result's dtype widened by a rule of the routine's own, which names the wider DataType | ratchet: counted, only goes down. Next: phase 3, with dtype.promotion: the bounded dtype is part of the ResultDType the resolver makes | dtype_named 166 |
| `bits.words` | bits as 64-bit words: packed, unpacked, counted (math/RawRows, compute/cpu/Popcount) | bits packed, unpacked, counted or masked by hand (word and shift arithmetic, a popcount, std::vector<bool>) outside the shared bit pieces | ratchet: counted, only goes down. Next: the bit loops of Gather.cpp and the order families move onto RawRows.hpp and Popcount.hpp; whether a result is bits or bytes is its dtype (BIT), held by dtype.promotion | bit_words 245 |
| `op.structure` | the result's class from the operation's algebra (core/StructureResolver, math/Pattern) | a per-operation structure rule (get_structure() compared or switched on outside the resolver) | ratchet: counted, only goes down | structure_tests 198 |
| `op.map` | the map family (math/MapFamily) | an element-wise operation written outside its family, or one that uses the family for part of its work: it needs a parallel loop, a value reader or a result of its own (one count for the four families) | ratchet: counted, only goes down. Next: a public operation is held to its family by running it (op.map's second lock); what is left here is a loop inside an operation that also uses the family | own_loops 169, own_readers 107, own_storage 223 |
| `op.map` | the map family (math/MapFamily) | a public operation (of any family) whose values are worked by a loop of its own, in C++ or in Python. Held by running it, not by reading its source: its row names its shared routes, and tests/engine/test_operation_routes.py measures that those routes, no other, did the work on all of the operand. Counted: the rows that name no route | ratchet: counted, only goes down | unrouted 14, moves 28 |
| `op.zip` | the zip family (math/ZipFamily, math/ZipEntry) | a binary operation written outside its family: it needs a parallel loop, a value reader or a result of its own (one count for the four families) | ratchet: counted, only goes down. Next: a public operation is held to its family by running it (op.map's second lock); what is left here is a loop inside an operation that also uses the family | own_loops 169, own_readers 107, own_storage 223 |
| `op.reduce` | the reduce family (math/ReduceFamily) | a reduction written outside its family: it needs a parallel loop, a value reader or a result of its own (one count for the four families) | ratchet: counted, only goes down. Next: a public operation is held to its family by running it (op.map's second lock); what is left here is a loop inside an operation that also uses the family | own_loops 169, own_readers 107, own_storage 223 |
| `op.scan` | the scan family (math/ScanFamily) | a cumulative operation written outside its family: it needs a parallel loop, a value reader or a result of its own (one count for the four families) | ratchet: counted, only goes down. Next: a public operation is held to its family by running it (op.map's second lock); what is left here is a loop inside an operation that also uses the family | own_loops 169, own_readers 107, own_storage 223 |
| `op.grid` | block-matrix grids lowered onto leaves (math/BlockOps) | a block-matrix operation that lowers its tiles itself | ratchet: counted, only goes down. Next: a public operation is held to its family by running it (op.map's second lock); what is left here is a loop inside an operation that also uses the family | own_grids 42 |
| `read.values` | the value reader and typed row readers (math/Values, math/ViewRead) | a kernel reads values through the storage's own pointer with the view rule re-derived | ratchet: counted, only goes down. Next: phase 1b, the rest: the read key locks the storages' pointers; an access::Layout (its public base, at(), stored_row()) still hands any kernel the bytes, and goes behind the key when the reader rewrite (ONE_READ_PATH.md phase C) leaves the value reader its only holder | layout_bytes 48 |
| `read.access` | the access planner: where a logical element is stored (math/Access) | stored offsets of a packed or windowed storage computed by hand | ratchet: counted, only goes down | packed_offsets 6, dense_origin 20 |
| `read.stored_rows` | the one source of the next stored rows (core/StoredRows) | a private read loop with I/O hints of its own, or file I/O outside core | ratchet: counted, only goes down | read_loops 14, raw_io 0 |
| `read.stored_rows` | the one source of the next stored rows (core/StoredRows) | a call that reads an operand more often than once, writes a result twice or past the writer, or makes a temporary file, let through by a row of the operator table that says more than the default (a read class, an exemption: core/Operators.inc) or by a hand-kept entry of the meter (KNOWN: today's breaches; DECLARED: until the table replaces it) | ratchet: counted, only goes down | reads 31, exempt 12, KNOWN 53, DECLARED 0 |
| `read.stored_rows` | the one source of the next stored rows (core/StoredRows) | a kernel reads a storage's bytes through its own pointer (the const data(), MemoryMapper::get_data() const), past the value reader and the stored-rows source | **key** `PYCAUSET_READ`: does not compile (4 planted violations) | 24 legacy files, read_keys 125 |
| `read.route_direct` | the read route asked directly, beside the source (core/ReadRoute) | the read route asked beside the source | tracks a bypass of `read.stored_rows` |  |
| `plan.entry` | a core::Plan made at the entry (core/MemoryPlan, math/EntryPlan) | a memory or placement decision made below the entry | ratchet: counted, only goes down | fit_questions 0, placement_questions 34, python_fit 0 |
| `plan.entry` | a core::Plan made at the entry (core/MemoryPlan, math/EntryPlan) | a plan made by hand, or storage made by the routine, outside the shared entry plan | ratchet: counted, only goes down. Next: phase 2: the factories take the call's plan; at run time the ledger's unplanned-placement breach (PYCAUSET_IO_CHECK) | own_plans 27, own_steps 2, own_storage 223 |
| `plan.entry` | a core::Plan made at the entry (core/MemoryPlan, math/EntryPlan) | a call's cost or route written in the routine (core::Cost, core::Route), beside the entry plan's | ratchet: counted, only goes down. Next: entry_plan takes a cost, and the routines with several routes move onto it (the plan's owner) | own_costs 26 |
| `plan.entry` | a core::Plan made at the entry (core/MemoryPlan, math/EntryPlan) | memory past RAM that the engine does not own: what is free answered from the OS's counters by several figures (a term counted twice), and a controller (the write-behind, the keep rule, give-back) writing out, pausing or releasing during a call beside its plan | ratchet: counted, only goes down. Next: phase 4e (LAYER_ENFORCEMENT.md 4.10): room conserved and the ledger equal to the device, tested on Linux and Windows; one core operation on owned buffers measured at real size; then the figures, the write-behind and the hints go | os_memory 6, shared_layer 19, write_loops 11 |
| `plan.entry` | a core::Plan made at the entry (core/MemoryPlan, math/EntryPlan) | a call that costs or runs something else than its plan said: predicted cost held against no measurement after, a route run that the plan did not choose, a second estimate beside the plan's (the progress line's, the BLAS turn's, a solver's own forecast). Seen only at run time | **open**: phase 4b: one cost per call from the plan (LAYER_ENFORCEMENT.md 4.9): the route by predicted cost, the meter holds measured <= predicted <= bound, the progress line reads the same record; the core tier of the operator table held to it at real size | core 30 (only grows) |
| `plan.sizes` | pass, panel or band sizes taken from the plan (working memory, a step's claim) | a pass, panel or band size fixed in the kernel (a constant of 1 MiB or more) instead of read from the plan's grant | ratchet: counted, only goes down. Next: phase 4: the registry's passes column, held by the CI meter (each operand once unless declared) | fixed_sizes 58 |
| `plan.questions` | the plan's static questions asked below the entry (Plan::of, keep, place, derived_fits) | the plan's static questions asked below the entry | tracks a bypass of `plan.entry` |  |
| `write.sink` | results written through the one sink (core/Stored, core/RangeWriter) | a kernel takes a writable pointer into a result's storage | **key** `PYCAUSET_RAW`: does not compile (7 planted violations) | 33 legacy files, raw_keys 161 |
| `write.sink` | results written through the one sink (core/Stored, core/RangeWriter) | file I/O outside core | ratchet: counted, only goes down | raw_io 0 |
| `write.sink` | results written through the one sink (core/Stored, core/RangeWriter) | a call that reads an operand more often than once, writes a result twice or past the writer, or makes a temporary file, let through by a row of the operator table that says more than the default (a read class, an exemption: core/Operators.inc) or by a hand-kept entry of the meter (KNOWN: today's breaches; DECLARED: until the table replaces it) | ratchet: counted, only goes down | reads 31, exempt 12, KNOWN 53, DECLARED 0 |
| `write.private` | a private writer reporting to the write-behind (to move onto the sink) | a private writer reporting to the write-behind | tracks a bypass of `write.sink` | write_loops 11 |
| `write.destination` | out= and in-place results (core/Destination) | an operation that takes out= or works in place with a destination rule of its own | ratchet: counted, only goes down. Next: phase 4: the registry's out= column, checked against the Python signatures | own_destinations 18, py_destinations 6 |
| `eval.lazy` | pending storage and recipes (core/LazyRecipe, lazy products and element-wise results) | an operation that asks itself whether an operand is pending, or takes its recipe apart, outside the shared recipe views | ratchet: counted, only goes down. Next: phase 4: the registry's lazy column, run by the atlas with PYCAUSET_LAZY on and off | lazy_questions 57 |
| `eval.lazy` | pending storage and recipes (core/LazyRecipe, lazy products and element-wise results) | a recipe that drops a value's cheaper form (points and a chart, factors, a generator) when it is computed, so later calls read the stored bytes | ratchet: counted, only goes down. Next: phase 4: the meter's relation (materializing never raises a later call's bytes: LAYER_ENFORCEMENT.md 4.8); a recipe answers `realized` with no default; a form is dropped only by a write | dropped_forms 4 |
| `eval.derived` | the derived-value cache (math/DerivedCache, math/DerivedAlgebra) | a result kept between calls outside the derived-value cache | ratchet: counted, only goes down. Next: phase 5: the syntax-tree checker tells a kept result from a setting or a counter | kept_state 49, py_kept_state 5 |
| `eval.derived` | the derived-value cache (math/DerivedCache, math/DerivedAlgebra) | a check or a derived quantity read again on every call (a symmetry or nan check before a solver), or read where the class already answers | ratchet: counted, only goes down. Next: phase 4: the meter's relations (a question asked twice of an unchanged value reads nothing; a more specific class never costs more: LAYER_ENFORCEMENT.md 4.8) | own_checks 10 |
| `run.scratch` | per-tile scratch from the buffer pool (core/BufferPool) | a kernel takes raw blocks from the buffer pool, memory charged to no plan | **key** `PYCAUSET_SCRATCH`: does not compile (2 planted violations) | 0 legacy files |
| `run.scratch` | per-tile scratch from the buffer pool (core/BufferPool) | a kernel's pool scratch (PoolScratch, charged to the call's plan) past the claims its plan made (40 GB in a structure check at n = 10^6: VALIDATION.md), held by the meter (tests/engine/test_scratch_meter.py) | ratchet: counted, only goes down | KNOWN 0 |
| `run.scratch` | per-tile scratch from the buffer pool (core/BufferPool) | large working memory taken from the heap (std::vector, new[]) with no claim | ratchet: counted, only goes down. Next: phase 5: the syntax-tree checker sees a size through a variable; PoolScratch is the charged form | heap_blocks 60 |
| `run.long` | Ctrl-C and progress inside a routine (core/LongRun) | a LAPACK or level-3 BLAS call outside cpu::blocking, which Ctrl-C cannot stop and the progress line does not see | ratchet: counted, only goes down. Next: phase 4: the registry's watched column, held by a test that interrupts each long operation | unwatched_blas 32 |
| `run.long` | Ctrl-C and progress inside a routine (core/LongRun) | a long serial loop that never checks for Ctrl-C | **open**: phase 4: the registry's watched column, held by a test that interrupts each long operation: how long a loop runs is not in its source |  |
| `run.threads` | the thread pool and its loop helpers (core/ParallelUtils) | a thread, an OpenMP region or a thread count of the routine's own | ratchet: counted, only goes down. Next: phase 5: the syntax-tree checker | own_threads 13 |
| `run.blas_turn` | one BLAS caller at a time for cubic work (BlasTurn, core/ParallelUtils, cpu/BlasGuard) | cubic BLAS work started beside the turn | ratchet: counted, only goes down. Next: phase 5: the syntax-tree checker follows a call through its wrapper | unwatched_blas 32 |
| `run.trace` | kernel and IO traces, debug events (core/DebugTrace) | none that changes a result, a dtype, the memory or the I/O | needs no block: a trace only reports which kernel ran. A routine without one computes the same values; it is missing from the atlas's kernel column, which a reader of the atlas sees. A failing atlas cell for a kernel without a route name (phase 4) would be a test, not a lock |  |
| `order.layer` | the order layer's relations and families (order/) | a kernel per representation and question: a family that asks for the lists, the chart or the stored bits itself, or walks bit words by hand | ratchet: counted, only goes down. Next: the order layer's own procedure (Order Layer.md, Extending it); its plans and walks are with the thread Move the order layer onto shared plans; its key follows the read key | order_routes 36, bit_words 245 |
| `py.import_operand` | the operand rule for array-likes (ops._import_operand) | a public function that converts an array-like itself | ratchet: counted, only goes down. Next: phase 5: every public function's operands pass through ops._import_operand | numpy_conversions 78 |
| `py.native` | calls into the extension module (_native., _ctx.native., native.) | none: calling the extension is how the package reaches the engine | needs no block: the row lists which package files call the extension, for the engine map's wiring; a call into the engine is the wanted route. The way around it, computing in Python or NumPy instead, is py.numpy_values, which has a count of its own |  |
| `py.numpy_values` | values or dtypes computed with NumPy outside printing and export (each a candidate for the engine) | values or dtypes computed with NumPy behind a PyCauset call | ratchet: counted, only goes down. Next: phase 5: at zero, a rule instead of a count | numpy_values 90 |
<!-- layers:scorecard:end -->
