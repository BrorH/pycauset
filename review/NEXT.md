# NEXT: start here (written 2026-12-07 late night, end of Windows session 21)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~160 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 20's is fe55bba.

## 0. Takeover in one paragraph
Everything is on `main` and pushed; CI and the sanitizers are green on b0bfd223. Session 21
(Windows) finished the block eigensolver (n = 10^6 top 10 in 344 s, was 623), ran testing rounds
19-22 with docs-only Agent testers (each found something; fixed or listed in VERIFY.md
248-298), and fixed CI on Linux (a daemon thread's exit unwinding through the GIL release). One
tester's call **froze the maintainer's PC** ((2 * C) @ x wrote a 320 GB dense temporary: fixed,
and guarded by `core/TempBudget.hpp`), and a 2,000,000-element sprinkle drove the machine's free
memory to ~2 GB even with an 8 GiB reserve. **The maintainer put memory safety into R1, first in
the queue**: PyCauset itself must keep the machine usable, with a headroom that adapts, and no
external tool may be what makes a run safe. Start there (§3.1).

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win over everything in `review/`; §6 item 11).
3. This file. 4. **`review/features/MEMORY_SAFETY.md`** (the design and the evidence).
5. `review/VERIFY.md` (rows 293-298 last). 6. LOG.md, "Session 21" (its last entries).
`review/R2.md` is R2 planning: do not start any of it.

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed;
  last code changes 12-21. **R1 ships when two testing rounds in a row find no wrong result in
  a core cell**: 0 of 2 so far (rounds 19-21 each found some, all fixed; round 22 found two at
  the number range's ends, open: 296-297).
- **Block eigensolver**: done. Windows n = 10^6 (62.5 GB): 15 passes of 19 s + a check = 344 s;
  bit-identical block products; every value checked by a fresh product; the dense hand-off (the
  basis reaching n) is LAPACK.
- **Definition-of-done boxes open** (R1.md §5): the machine stays usable (new, item 11); honest
  docs (f); verified beyond its own tests (the clean rounds); the five additions (the named
  Pauli-Jordan function waits on the maintainer); "no operation takes seconds" (to re-measure).

## 3. Next, in order
1. **Memory safety** (R1.md item 11, `features/MEMORY_SAFETY.md` §5 gives the order): measure
   first (a sprinkle at ~1.5x the machine's RAM, sampling MemAvailable / Dirty / Writeback / PSI
   on Linux, available memory and the modified page list on Windows), then the OS pressure
   signal, PyCauset's own footprint, a dirty-data budget checked every ~32-64 MB of output (the
   sprinkle first), resident parts that give way, a pause without the 5 s cap, pressure-aware
   placement, and `tests/scale/test_memory_safety.py` (sized from the machine, with a balloon
   process holding ~40% of RAM; on Linux also under a cgroup limit). Linux and Windows code
   both: CI compiles and tests the side you are not on. Windows verification and the
   2,000,000-element run on the maintainer's machine come after the Linux evidence.
2. **The open integer routes that write a matrix out dense** (VERIFY 294-295): an exact integer
   matrix-vector kernel over the stored rows (int128 sums); overflow detected without a dense
   temporary. Guarded meanwhile (MemoryError), so no longer dangerous.
3. **Round 22's open rows**: 296 (integer products in [2^63, 2^64) refused: uint64 as documented),
   297 (folded factors skip the overflow the view shows); then 284, 287-289, 292, 267-271, 273,
   275-277, 279-280.
4. **R1 9(c)**, Linux only (ctest): MemoryGovernor.cpp `read_cgroup_memory` choosing the loosest
   level, v1's `"total_inactive_file"` read as `"inactive_file"` (MemoryGovernor is the file the
   memory work touches: do these first there).
5. **Testing round 23** once item 1 is in: the three tester briefs of rounds 20-22 (random
   programs against NumPy; a physicist's workflows; large sizes and out of core), docs only, new
   seeds, the known rows listed. The engine's own guards are what keeps a run safe now.

## 4. Notes for either machine
- **Linux VM**: `pip install scipy-openblas64==0.3.34.481.3`, `cmake -S . -B build/cpp
  -DCMAKE_BUILD_TYPE=Release`, `tools/build.sh`; CI-equivalent check `-DPYCAUSET_WERROR=ON
  -DBUILD_TESTS=ON` then ctest. Check its RAM, cores and disk first (`free -g`, `nproc`, `df -h`);
  the memory test sizes itself from them. PSI needs a kernel with CONFIG_PSI
  (`cat /proc/pressure/memory`): if absent, say so in LOG.md and use the documented fallback.
- **Windows** (the maintainer's PC, in use while agents work): `vcvars64.bat` (VS 2022), `cmake
  -S . -B build/win_msvc -G Ninja -DCMAKE_BUILD_TYPE=Release`, `cmake --build build/win_msvc`,
  copy `_pycauset.pyd` into python/pycauset; VS 18 into build/win_msvc18 (compile only) after a
  header change. **No run larger than RAM on this machine until item 1 is in.** Temperatures:
  LibreHardwareMonitor (the maintainer starts it).
- pytest's `-o pythonpath=X` does not replace pyproject's `python`; to test a side copy of the
  package: `PYTHONPATH=X -o pythonpath=` (session 21 learned this the hard way).
- ruff: check the tracked files (`ruff check $(git ls-files python tests benchmarks tools | grep
  '\.py$')`); the maintainer's tree has old untracked benchmark scripts that fail it.
- `tools/pytest_shards.py` exits 1 when no `timed` test is selected (the atlas): read the counts.
- CI runs `-m "not timed"`; the sanitizer job skips every timed test (tests/conftest.py).

## 5. Questions for the maintainer (open)
- **The named Pauli-Jordan function** (one of the five additions): its name and what it returns.
- **Block width 4 as the default** (was 8; one fixed width for every machine) and the block
  solver in RAM (level with Arnoldi or faster): fine for R1?
- **94**, **77**, the zero signs (94 / 132 / 118 / 179 / 219 / 284), **201**'s sum digits,
  **58**'s uint64 side effect: their VERIFY rows.
- One progress bar per long call instead of one per pass: after R1?

## 6. Branch, pushing, the maintainer
Work on `main`, commit and **push to `main` without asking** (maintainer, 2026-12-07); before a
push: `git fetch`, check `origin/main` is an ancestor (fast-forward), and that no sanitizer run is
in progress (a push cancels it). Push in batches; look at CI after every push (~6 min; ~20-35
when a header every unit includes changed). No PyPI uploads. **Keep working without being told
to continue**; stop only for a decision that is the maintainer's. At the end of a turn: done,
next, plan health, in plain words; say plainly when the maintainer is wrong. **Never open a plot
or browser window.** Absolute time is what counts for speed.

## 7. Gates (before every commit)
```
PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine -q -p no:cacheprovider
PYTHONPATH=python python tools/pytest_shards.py 4 tests/atlas -q -p no:cacheprovider
ruff check <tracked python files>
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
Run them in the background; never build while they run. After a binding change:
`tools/gen_stub.py`; after a docstring change: `tools/gen_api_docs.py`.

## 8. Working rules
- **Safety is the product's job** (maintainer, 2026-12-07): no impromptu external tools to make a
  run safe; PyCauset's own guards must, and a test in the project proves it. Do not lean on the
  old scratchpad watchdog.
- Every fix: a regression test that fails before the fix (check it against the old build), its
  docs in the same commit; comments say what and why, never which session. A test that changes a
  process-wide setting restores it; one asserting a wall-clock bound carries `@pytest.mark.timed`.
- No finding is explained away: fixed, deferred (listed) or accepted by the maintainer.
- Profile or bisect before guessing. Log what was done and found in LOG.md.
- Testers: docs-only Agent subagents (they may not read the sources or tests); every finding
  re-run by the session before acting on it.
- Side work when idle: compile time, compile RAM, library size (R1 work first).

## 9. Not R1 (R1.md §7, R2.md)
Coordinates instead of stored causal matrices and a new operator layer (R2.md); block products
for other classes; explicit reads on Linux; fast save; Ctrl-C with resume; AVX-512; `diagonal` as
a view; the poset builder; BlockMatrix; a finer ParallelFor grain for Ctrl-C in long loops.
