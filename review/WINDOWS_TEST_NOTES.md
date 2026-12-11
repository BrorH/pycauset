# Windows Test Notes

Observations from the maintainer's hands-on Windows session. Same format as
review/LINUX_TEST_NOTES.md: what was seen, the maintainer's position, and pointers where any were
found. Notes are recorded as reported; nothing here was verified unless a note says so.

## Read first: every issue here is a class of issue, not a single case

The maintainer cannot test every operation by hand. Each problem below was found on one
operation, but whoever fixes it must **check whether the same problem exists in every other
operation it could apply to, and fix it there too**. The maintainer would be just as disappointed
to hit it in, say, element-wise multiplication.

The behaviours to sweep across all operations (especially long and out-of-core ones):

- **Ctrl-C** acts quickly, and once it registers, the progress line stops or says it is
  stopping (the load and `C @ C` save notes below).
- **Progress line:** never goes backwards, shows "estimating…" until it has an estimate, and
  names the phase that is actually running, such as evaluating a lazy expression versus writing
  (the progress-percentage bug and the save note).
- **Lazy evaluation made visible:** wherever a lazy result is forced by another call (save, print,
  conversion, ...), the time is attributed to the evaluation, not to the call that forced it.
- **Load / save speed** for every object type, not only the causal set (the causal-set load
  note). Checksum cost is measured at small sizes too (n ≈ 10,000).
- **Size arguments** accept integer-valued floats (`1e3`) wherever a count or size is taken, not
  only in `pc.causet`.

A fix closes a note only once the sweep is done, with tests across operations (for example the
atlas, tests/atlas), not just for the operation where it was first seen.

## Machine and runtime

Collected 2026-12-11 at the start of the session.

- OS: Windows 11 Home, version 10.0.26300 (build 26300), 64-bit
- CPU: Intel Core i9-10850K @ 3.60 GHz; 10 cores / 20 logical CPUs
- RAM: 31.9 GiB total; 8.9 GiB free when specs were collected
- Virtual memory (RAM + page file): 34.1 GiB total
- Storage: `C:` has 387 GiB free (543 GiB used)
- Python: 3.12.10
- PyCauset: 0.7.1.dev434, from the repository checkout (`python/pycauset`)
- NumPy: 2.4.0

The memory and disk figures are snapshots at session start, not measurements during any run.

## 2026-12-11: `pc.causet` refuses `n=1e3`

### Observation

When creating a causal set, the maintainer likes to write the size as `1e3` rather than `1000`.
PyCauset currently accepts only integers there, and `1e3` is a Python float, so it is refused.

### Maintainer's position

A float that is exactly an integer should be accepted as the size:

- `1e3` and `100.0`: accepted (read as 1000 and 100).
- `2.8` and `100.0001`: refused.

Recorded only; the exact error message and which arguments besides `n` are affected (for example
a sprinkling's point count) were not checked.

## 2026-12-11: Ctrl-C during a load from disk takes a long time to act

### Observation

`Ctrl+C` was pressed while a file was loading from disk. The interrupt did work eventually, but it
took a long while to take effect, and meanwhile the process looked hung. To investigate.

Not recorded: the file's size and type (matrix, vector, causal set), the call used (`pc.load` or
`CausalSet.load`), and roughly how long the delay was.

### Pointers (from reading, not tested)

- `pc.load` is `load` / `_load_once` in python/pycauset/_internal/persistence.py. By default
  (`verify=True`) it reads the whole payload once to compare it with the saved checksum.
- That checksum pass is `payload_checksum` in src/bindings/bind_core.cpp. It runs with the GIL
  released, under `released_and_watched`, and calls `core::long_run_tick` (which throws on
  Ctrl-C, src/core/LongRun.cpp) once every 64 MiB. On a file that is not yet in the OS cache,
  each 64 MiB step is a page-faulting read through the memory map, so each check could be
  noticeably far apart on a slow disk. Whether that explains "a long while" was not measured.
- Other load phases (reading the header and metadata, mapping the payload, the derived-value
  cache check around line 868 onwards, `CausalSet.load` in python/pycauset/causet.py) were not
  checked for interrupt points. Which phase the delay was in is unknown.

## 2026-12-11: loading a 100,000-element causal set takes 67 s; sprinkling it takes 1.6 s

### Observation

A causal set of n = 100,000 (`seed=2`, default spacetime) was sprinkled and saved to
`c1test.pycauset`. A later script loaded it back:

```python
import pycauset as pc
from datetime import datetime as dt

pc.set_bool_print("blocks")

start = dt.now()
c1 = pc.causet(100000, seed=2)
print(dt.now() - start)          # 0:00:01.591353

start = dt.now()
c1 = pc.load("c1test.pycauset")
print(dt.now() - start)          # 0:01:07.394626
```

Sprinkling takes about 1.6 s, while loading the same set from disk takes **1 min 7 s**: about 42
times slower than computing it from scratch. While it ran there was no sign of progress, and it
looked stuck. (This may be the same load where Ctrl-C was slow to act, see the note above.)

### Maintainer's position

Loading is far too slow and must be looked at. The file already holds the 1s and 0s in the
storage format, so loading should not copy and rebuild the matrix. It should use the file in place,
except for a matrix small enough to fit in RAM, where reading it into memory is fine; that choice
should be made dynamically.

### Pointers (from reading, not timed)

- **No copy:** `_load_once` (python/pycauset/_internal/persistence.py) opens the payload with
  `native._open_storage(..., path, data_offset, ...)`, which maps the file in place. So the
  maintainer's main worry, a copy-and-rebuild, does not appear to be what happens.
- The payload is about 625 MB: the strict triangle of 100,000 x 100,000, one bit per pair. Reading
  that once from an SSD should take seconds, not a minute.
- What load does after mapping, each a full pass over the matrix:
  1. `verify=True` (default): `native._payload_checksum`, one read of the payload
     (src/bindings/bind_core.cpp).
  2. For a causal set, `CausalSet(..., matrix=obj, validate=False)` still calls `_order_matrix`
     (python/pycauset/causet.py), which runs `native._causal_input_check` (twice, once before
     and once after the diagonal step) and `pc.trace(B)`. `validate=False` skips only the
     O(n³) order check, not these.
- Suspected but not measured: one of these passes running per element instead of per word on
  the bit matrix. At 5 × 10⁹ pairs, about 10 ns per pair gives about 50 s, the right order of
  magnitude. A per-phase timing of the load is the next step.
- Workaround to try: `pc.load(path, verify=False)` skips the checksum pass. That would show
  whether the checksum is the slow part.

### Follow-up: `verify=False` is just as slow, so the checksum is not the cause

Rerun with `pc.load("c1test.pycauset", verify=False)`: **1 min 18 s** (67 s before, with the
checksum). Skipping the checksum did not help; the time is elsewhere in the load. The remaining
suspects are the causal-set passes in `_order_matrix` (`_causal_input_check` twice and
`pc.trace`) and anything else on the path. Still not timed per phase.

Caveat: this run, like the sprinkle below, was made with other causal-set processes running in the
background, so the timings are noisy. The difference between 67 s and 78 s means little.

### Maintainer's position: checksums off by default, if they cost noticeable time

**Conditional; to be measured before deciding.**

- Checksums become an **option, off by default**, *if* they add a considerable share of the load
  time. The user is not to be held by the hand too much, and NumPy does not checksum its stored
  arrays either.
- The rule behind it: an extra cost is fine when it adds seconds to something that already takes
  minutes, and not fine when it adds seconds to something that takes seconds.
- The size that matters most is the "small" one: about **n = 10,000**. That is small to this
  project but big to many users, and loading it should feel impressively fast. The maintainer's
  made-up example: if a load takes 2 s without the checksum and 3-4 s with it, that is a reason to
  turn it off by default.
- **To do:** measure load time with and without `verify` at n ≈ 10,000 (and a few sizes around it,
  up to 100,000) once the load itself is fixed. The 100,000 runs above cannot answer this, since
  something else dominates their time. Decide the default from those numbers.
- The maintainer was told the checksum hardly affects read speed. The `verify=False` run above is
  consistent with that for this file, since it was no faster.

Agent's note on NumPy (from background knowledge, not checked): `.npy` files (`np.save` /
`np.load`) carry no checksum at all. `.npz` files are zip archives, and Python's `zipfile`
stores a CRC-32 per member and checks it when the member is read in full, so `np.load` of an `.npz`
does verify, as a side effect of the zip format.

### Follow-up: the bare causal matrix loads in 0.2 s

The same sprinkle (n = 100,000, `seed=2`) was made again, and this time only its causal matrix was
saved, not the causal set. Loading that matrix took about **0.2 s**. So the slowness is specific to
loading a **causal set**, not the matrix underneath it. That narrows the problem to the causal-set
part of the load: the `object_type == "CausalSet"` branch of `_load_once` and the
`CausalSet(..., matrix=obj, validate=False)` constructor (with `_order_matrix`'s checks). The
payload mapping and checksum are shared with the matrix load, which is fast.

## 2026-12-11: saving `C @ C` at n = 100,000 is estimated at 15-30 min; progress gives no ETA at first

### Observation

A 100,000 x 100,000 integer matrix, the product of two causal matrices (path counts; the
top-right entries are around 99,000), was saved to disk.

- A progress bar appeared, which the maintainer liked, but for roughly the first minute it showed
  **no time-remaining estimate**. Then an estimate appeared: first about 30 min, soon after about
  15 min.
- It was not clear why the estimate was missing at first. The maintainer assumes it needs some
  work done before it can estimate, but nothing said so.
- Other causal-set processes were running in the background during this run.

### Maintainer's position (progress line)

While the estimate is not yet available, the progress line should say so openly, for example
"estimating time remaining…", perhaps with a countdown to when the first estimate will appear.
An estimate need not be accurate; having one, or knowing when it will come, is what matters. The
exact form is left to the implementer.

### Is 15-30 min realistic? Agent's assessment (from the docs and review/LOG.md, not measured now)

Probably not; the earlier measurement on this machine is about 10 times faster.

- `C @ C` of a causal matrix is **lazy** (documentation/guides/Lazy Evaluation.md): forming it costs
  nothing, and the product is computed when it is first read. Here that is the save. So "saving"
  includes computing the whole product, not only writing it.
- At n = 100,000 the counts need `int32` (above n = 32,769, review/R1.md), and the result is a
  strictly upper triangular matrix: about 5 × 10⁹ entries × 4 bytes ≈ 20 GB. That is more than
  the free RAM (about 9 GB at session start), so it goes out of core.
- review/LOG.md (R1 item 4, first out-of-core runs, this machine with C: on NVMe): n = 100,000,
  `C @ C` into an 18.6 GB file in **74 s**. A save that also writes the result into the
  `.pycauset` container might write those ~19 GB twice, which adds tens of seconds, not tens of
  minutes.
- So about 1.5-3 min is the expected order for compute plus save on a quiet machine. 15-30 min
  points at something else: background processes competing for the disk and memory (most likely
  here), memory pressure making Windows page, or a regression in the save path for large integer
  triangular matrices. It should be rerun on a quiet machine before anything is concluded.
- An early estimate is unreliable by nature (it extrapolates from the first stretch of work), so
  the drop from 30 to 15 min is not itself suspicious.

### Ctrl-C during this save: 30+ s to stop, and the progress line kept ticking over it

`Ctrl+C` was pressed during the save. PyCauset registered it (a stopping message was printed), but:

- the progress line's timer **kept ticking**, which told the user the work was still running;
- because the progress line kept redrawing, the stopping message ended up printed **above** the
  saving line, so the latest thing on screen still said "saving";
- it took **30+ seconds** to actually stop.

Maintainer's position: Ctrl-C must be faster and better here. Once an interrupt is registered,
the progress line should stop (or switch to saying it is stopping), not keep counting as if
nothing happened.

Related: the earlier slow Ctrl-C during a causal-set load (note above), and VERIFY row 262 (Ctrl-C
in `C @ C` stops when each thread ends its current piece, about 1/16 of the call, measured 1.8-3.3 s
at n = 40,000). At n = 100,000, out of core, with a background load on the machine, a piece is far
longer, which may be the cause here. Not checked.

### Make the progress line say what is actually taking the time

After the explanation above, the maintainer saw that the save was mostly computing the lazy
`C @ C`, not writing. That was not visible, and it made saving look like the slow part.

Maintainer's position: not everything can be ultra verbose, but since the progress line is already
printing, it should name what is really taking the time. For example, "evaluating lazy product
C @ C" and then "writing to disk", instead of only "saving". (In debug mode this is the kind of
thing to narrate in full; see the debug-mode note.)

### To do

More testing of this path is wanted: lazy `C @ C` evaluated by a save at n = 100,000 (out of
core), on a quiet machine. Measure the time, how long Ctrl-C takes to act, and what the progress
line shows during it.

## 2026-12-11: `c.L` as the link matrix, next to `c.C`

### Observation

In causal-set work the causal matrix is usually called `C` and the link matrix `L`. `c.C` works
as a shortcut for the causal matrix, but there is no `c.L`. The maintainer at first thought no
link matrix was implemented at all.

### What exists (checked in the code and docs)

The link matrix is implemented as a **method**, `c.links()` (python/pycauset/causet.py; documented
on the CausalSet API page under "links"). It returns the transitive reduction as a bool packed-bit
`TriangularMatrix`, computed on the bits without forming `C @ C`. There is no `L` property and no
`link_matrix` alias.

### Maintainer's position

`c.L` should be a shortcut for the link matrix, as `c.C` is for the causal matrix. Links are
often very useful.

### Agent's notes

- **Correction to the premise:** the causal matrix *can* be recovered from the links. For a finite
  causal set the order is the transitive closure of its links (the Hasse diagram determines the
  poset), so `C` is the transitive closure of `L`. Each determines the other. Neither direction is
  free at large n: both are bitwise passes over the matrix (the engine's `links()` takes about 5 s
  at n = 100,000; the cost of a closure from `L` was not checked). This matters for the open
  question of what to store (the earlier Linux note on
  how to represent a poset): links alone are a complete representation.
- **Design point for the implementer:** `c.C` is free (the stored matrix), but `c.L` would compute
  on first access (about 4.9 s at n = 100,000 per review/LOG.md). An attribute that silently costs
  seconds may surprise; it would want caching through the derived-value cache
  (include/pycauset/math/DerivedCache.hpp, per CLAUDE.md's no-caching-elsewhere rule) so repeated
  `c.L` does not recompute, and a progress line for large n.
- Loading: a causal set built "in a way that produces links" keeping them (the maintainer's lazy
  approach in the Linux notes) would make `c.L` free in those cases.

## 2026-12-11: `M ** 2` raises `TypeError`

### Observation

```python
c = pc.causet(10000, seed=6)
C = c.C
A = (C + C.T)**2
print(A)
```

```
TypeError: unsupported operand type(s) for ** or pow(): 'pycauset._pycauset.SymmetricMatrix' and 'int'
```

### Maintainer's position

As in NumPy, `M ** k` should just work and be the **element-wise** power.

### What exists (checked in the docs and code)

A known, documented gap. documentation/guides/Differences from NumPy.md, "What PyCauset does not
have (yet)", lists `M ** 2` → `TypeError`, with the workarounds `M * M` (element-wise) and
`pc.matrix_power(M, 2)` (the matrix power). No `__pow__` is defined on the matrix classes.

### Same table, same kind of gap (agent's pointer)

Under the "check every operation" rule at the top, the rest of that table is the natural list to
look at alongside `**`. Each currently raises, and the user is sent to NumPy, which means the
matrix must fit in RAM:

- `abs(M)` / `np.abs(M)`
- `M // k`, `M % k`
- `M << k`, `M >> k`
- `M.max(axis=...)`, `M.min(axis=...)` (only whole-matrix max / min)
- `std`, `var`, `cumsum`, `prod`, `argmax`, `sort`, `clip`, `round`
- `flatten`, `ravel`, `reshape`
- `float(M)` / `M.item()` of a 1 x 1 matrix
- `np.eye` (PyCauset has `pc.identity`), `np.arange`

`**` was asked for explicitly here, and `argmax` in the `where` / `nonzero` note above.

## 2026-12-11: the same sprinkle took 2.5 s once and 1.6 s another time

### Observation

`pc.causet(100000, seed=2)`, the same seed and size as above, took **2.5 s** on one run and about
1.6 s on the earlier run. There is no good reason for the same sprinkle at the same size to vary
that much.

Caveat (the maintainer's): other causal-set processes were running in the background during
these runs, so this may just be load on the machine. Recorded so it can be rechecked on a quiet
machine; if it holds up there, it is worth a look.

## 2026-12-11: more debug / verbose insight into what the engine is doing

### Maintainer's position

More debug modes and insight are wanted, mainly for the maintainer and for users who want to see
what is happening under the hood. Something like a `.debug` flag or a verbose-printing setting
that, when set to true, reports events such as:

- spilling to disk (out-of-core storage kicks in);
- the module making a decision on the user's behalf (for example choosing a solver, kernel or
  storage mode);
- a big process starting.

The mode is meant to be **very verbose**; that is its whole point. It should narrate what it is
doing as it does it, for example "now running an eigensolver at this scale, with this method",
rather than only flagging rare events.

Recorded only; the existing warning, progress and logging facilities were not checked, and the
name and shape of the switch (a global setting, a context manager, an environment variable) are
not decided.

### A banner when debug mode is turned on

When debug mode is switched on (at the start of a script), it should first print:

- the computer's information (OS, CPU, cores, RAM, free disk, and similar);
- information about the module instance: PyCauset version, where it is loaded from, build and
  BLAS details, and similar;
- perhaps whether a newer PyCauset version is available;
- timestamps, such as when the run started.

Agent's note: an "is a newer version available" check needs the network (asking PyPI or
GitHub), so it is the one part that is not free and not local. It would want a timeout and should
never make a run fail or wait.

### Documentation: a debug section, which also lists `pc.set_bool_print`

The documentation will get a **debug section** covering this mode and related insight tools.
`pc.set_bool_print` (printing bool objects as a grid of blocks, db117566) belongs there as well as
in the visualization part of the documentation (the maintainer believes it has, or will have, an
"in the terminal" section there). Listing it in both places is the intent.

Not checked where `pc.set_bool_print` is documented today.

## 2026-12-11: a timing wrapper, `pc.time` / `pc.timeit`

### Maintainer's position

Wanted: a function (name not settled: `pc.time`, `pc.timeit` or similar) used like

```python
eigs = pc.time(pc.eigh(iD, k=10))
```

It returns exactly the object it was given, unchanged, and prints how long the process took to
the terminal, in seconds, milliseconds or whatever unit reads best. It should also be listed in the
debug section of the documentation (see the debug-mode note above).

### Agent's note (from Python semantics, not checked against the code)

Python evaluates `pc.eigh(iD, k=10)` before `pc.time` is called, so the wrapper only receives the
finished result and cannot see how long it took, unless the result is lazy and `pc.time` forces
it (the engine has a lazy mode, `PYCAUSET_LAZY`, but whether `eigh` results are lazy was not
checked). Shapes that time the call regardless: `pc.time(pc.eigh, iD, k=10)`, or a context
manager `with pc.time(): eigs = pc.eigh(iD, k=10)`. Which shape to offer is the maintainer's
decision.

## 2026-12-11: no `pc.where`, `pc.nonzero`, `pc.argmax`, `pc.argwhere`

### Observation

The maintainer asked for an equivalent of `np.where`. There is none. A search of the Python
package, the stub, the bindings and the docs found no public `where`, `nonzero`, `argwhere`,
`argmax`, `argmin`, `argsort`, `flatnonzero` or `select`. The only `where` is the `where=` keyword
of `pc.min` / `pc.max` / `sum` / `mean` / `any` / `all`, which accepts only its default (`True`);
anything else is refused as unsupported.

### Maintainer's position

Wanted, with NumPy's behaviour:

- `pc.where` (like `np.where`)
- `pc.nonzero` (like `np.nonzero`)
- `pc.argmax` (like `np.argmax`)
- `pc.argwhere` (like `np.argwhere`)

"All these should have equivalents in PyCauset." By the same reasoning the close siblings
(`argmin`, `flatnonzero`, `count_nonzero`) probably belong in the same family; that extension is
the agent's suggestion, not the maintainer's words.

### Why: matrices bigger than RAM, at NumPy's speed

The main reason for these is **matrices bigger than RAM**. Today a user can already apply NumPy's
versions to a causal-set matrix, but that only works while the matrix fits in memory. PyCauset's
own versions must work out of core.

They must also be **comparable in speed to NumPy** on matrices that do fit in RAM (the atlas timing
gate in Adding Operations.md measures this).

Agent's note (arithmetic, not checked against the code): for `nonzero` / `argwhere` the *output*
can be far larger than the input. A causal matrix stores one bit per entry, but each relation found
becomes a pair of 64-bit indices (128 bits), so a dense causal set (a sprinkling has roughly
n²/4 relations) gives an index list about 64 times the size of its stored (triangular) bit matrix.
At n = 300,000 that is a ~5.6 GB bit matrix and ~360 GB of indices. Out of core therefore has to cover the results
(disk-backed, or streamed in chunks), not only the input.

Which forms of `where` are covered (`where(cond, x, y)`, `where(cond)` giving indices, or both) is
not decided. These would go through the procedure in
documentation/project/protocols/Adding Operations.md.

## 2026-12-11: BUG: progress percentage still jumps on heavy operations

### Observation

During a heavy operation, the progress line's percentage (and with it the time-remaining
estimate) is still inconsistent: it jumps all over the place. This was seen with the newest
build, after today's fix that was meant to address exactly this.

### Confirmed to be on the newest code

- Today's fix is dc487c8d (2026-12-11 13:53, VERIFY 460). Iterative top-k solves now draw their
  progress from convergence through `core::OwnProgress`, so the bar should no longer restart with
  every pass. Its test is `test_the_progress_line_of_a_top_k_solve_never_goes_back` in
  tests/engine/test_regressions.py.
- `.venv` has no copy of PyCauset of its own. `.venv\Lib\site-packages\pycauset-repo.pth` points
  at the repository's `python/` folder, so it loads `python/pycauset/_pycauset.pyd`.
- That `.pyd` was built at 14:23. The Ninja log shows `LongRun.cpp`, `CpuIterative.cpp` and
  `CpuBlockKrylov.cpp` recompiled before that link, and no file under `src/` or `include/` is
  newer than the `.pyd`. Local `main` matched `origin/main`.
- The fix's test passes when run with `.venv`'s Python (1 passed).

So the fix is in the module that was running, and its test scenario passes, but the jumping is
still seen in practice.

### Open (not checked)

- Which operation and size the script ran was not recorded. The fix covers iterative top-k eigen
  solves only. Per the commit, the block solver reports its convergence (never goes back), while
  Arnoldi's progress is drawn from time alone. Other long operations are not covered by that
  change.
- Whether the jump is in the percentage, the time-remaining figure, or both.
