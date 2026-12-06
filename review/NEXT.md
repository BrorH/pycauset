# NEXT: start here (written in session 19, 2026-12-06 afternoon, Windows)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~130 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 18's is 1d7398f.

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win over everything in `review/`).
3. This file. 4. **`review/VERIFY.md`**: 227 findings with their state. 5. LOG.md, "Session
   19", for the detail.

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed;
  last code changes 12-21. **R1 ships when two testing rounds in a row find no wrong result in
  a core cell.** Round 15 (testers P, Q, R) found six in float32 / float64 cells, all fixed: the
  count starts at the next round (none run since).
- Session 19 (Windows) built session 18's C++ with VS 2022 (gates green) and fixed 192's
  matrix-matrix part, 214, 221 (and its Windows half: the concurrent save failed), 196, 198,
  202-208, 224 (part). 220's exit half does not reproduce on Windows; fork is Linux only.

## 3. Next, in order
1. **CI** on the session-19 push (red first). VS 18 compiled it locally (see LOG).
2. **220 (hang, Linux)**: with 2+ threads, `os.fork()` or interpreter exit while another thread
   is in BLAS / LAPACK deadlocks. The pool's fork handlers (pthread_atfork) and exit-time join.
3. **Another testing round** (the main work now): new snapshot from HEAD, testers that may not
   read tests/ or the C++; new seeds, sizes and scopes: matrix-matrix products with inf / nan
   on every class pair (192's new rule), scalar ops changing dtype on structured classes (198),
   out-of-RAM sizes, the bindings' error paths, fork / threads (Linux), load during save.
4. **One-liners left**: 201, 191, 219, 224's thread-count bits (route of 117 / 151), 185's
   remainder; 225 (float16 `T @ T` dense, niche).
5. **Speed**: 218 (`bool + bool` 8.7x NumPy on one thread), 189, 190, 59, 60.
6. `python -m tests.atlas.large` and `pytest tests/scale` after the kernel changes (not run in
   session 19: 192 adds a scan to structured float products, 198 changes the scalar kernels).

## 4. Windows notes
Build: `vcvars64.bat` (VS 2022 BuildTools) then `cmake -S . -B build/win_msvc -G Ninja
-DCMAKE_BUILD_TYPE=Release`, `cmake --build build/win_msvc`, copy the .pyd / .dll into
python/pycauset (a two-line .bat in the session scratchpad did it). VS 18: the same into
build/win_msvc18. Known Windows items: the wheel-only complex64 astype failure, the flaky
element-access timing test, inv's slowdown under the reserve. Python's `open()` does not share
delete on Windows: a file a save may replace is read with `fs.open_for_read`.

## 5. Questions for the maintainer
- **228**: complex products (`D @ X` with X complex holding inf, triangular / causal /
  antisymmetric too) do not skip structural zeros (nan where 1 + 0j is right). Deferred under
  "complex infinities are not R1" (R1.md §8); confirm, or the real rule's complex twin is
  about a day's work.
- **227**: division by zero gives NumPy's values but no RuntimeWarning (and ignores
  `np.errstate`). Following NumPy (226's answer) means warning as NumPy does; or document it.
- **128** (proposal in VERIFY), **94**, **77**: see their rows.
- Decisions applied this session (the zero / infinity standard is in R1.md §8; the others
  are not yet): `v.T @ w.T` raises
  (NumPy's (1, n) @ (1, m)); `pc.dot` with a `v.T` operand is `matmul`; a Python scalar is
  weak (rounded to a float32 / float16 operand's precision where NumPy 2 does: comparisons;
  arithmetic only where the rounding leaves the range, otherwise the documented last digit).

## 6. Branch, pushing, the maintainer
Work on `main`, commit and push to `main`; no pull requests. **Push rarely, in batches.**
Before a push, look for a sanitizer run in progress: a push cancels it. A prose-only push
starts no sanitizer run. Look at CI after every push (~6 min; ~35 when a header every unit
includes changed). No PyPI uploads until the release. **Keep working without being told to
continue**; stop only for a decision that is the maintainer's. At the end of a turn: what was
done, what is next, how the plan looks, in plain words; product questions high level; say
plainly when the maintainer is wrong. **Never open a plot or browser window** (figures go
to files; tell agents the same). **Absolute time is what counts** for speed (microseconds
and milliseconds on small inputs do not matter; seconds do), except per-element access and
iteration, which must be fast because people loop.

## 7. Gates (before every commit)
```
PYTHONPATH=python python -m pytest tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider
PYTHONPATH=python python -m pytest tests/atlas -q -p no:cacheprovider
ruff check python tests benchmarks tools
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```
Windows (a6be825): engine shards all passed (~7,960 tests), lazy off 7,817 / 72, atlas 48. Run them
with `run_in_background`, never `( ... &)`; never build while they run.
After a binding change: `tools/gen_stub.py`; after a docstring change: `tools/gen_api_docs.py`.

## 8. Working rules
- **Side work, standing (maintainer, 2026-12-06):** while a run is going and resources are
  spare, find where compile time, compile RAM and library size come from and cut them (the
  per-dtype x per-structure combinations make the build slow and the project look huge). Own
  R1 work first; never push the machine for it. Results in LOG.md ("Compile cost").
- Every fix: a regression test in `tests/engine/test_regressions.py` (it must fail before the
  fix: check it) and its docs in the same commit; comments say what and why, never which
  session. A test that changes a process-wide setting restores it; one that asserts a
  wall-clock bound carries `@pytest.mark.timed`.
- No finding is explained away: fixed, deferred (niche cell, listed) or accepted by the
  maintainer. A finding that was the tester's (or your) mistake is withdrawn in VERIFY.md
  with the evidence (entry 26 is the example).
- Profile or bisect before guessing. Log what was done and found in LOG.md.
- The Windows machine's tables (`TIMING_WIN.md`, the dated Windows tables in BENCHMARKS.md)
  are its own; the VM's are `TIMING.md` and "Current numbers".

## 9. Leads that are not R1 (details in LOG.md, R1.md §7)
The read path without memory mapping (~1.7x on every out-of-core pass; the maintainer wants
disk-bound work to count: decide after the bug list whether it fits before the 21st); the
real skew-symmetric solver; AVX-512 kernels; `diagonal` as a view; the R2 poset builder
(Roadmap); BlockMatrix beyond experimental; resume after power loss.
