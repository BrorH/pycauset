# NEXT: start here (written at the end of session 18, 2026-12-06 morning, Linux cloud VM)

This file is the current state only. **Rewrite it at the end of each session (keep it under
~130 lines); never append history to it.** History goes in LOG.md, decisions in R1.md §8.
Older handoffs are in git (`git show <commit>:review/NEXT.md`): session 17's is 8f5c9ea.

## 1. Read, in this order
1. `CLAUDE.md`. 2. **`review/R1.md`** (§8 decisions win over everything in `review/`).
3. This file. 4. **`review/VERIFY.md`**: 224 findings with their state (45 open, 7 partly
   fixed). 5. LOG.md, "Session 18", for the detail.

## 2. Where R1 stands
- **Deadline 2026-12-24.** From 12-18 only wrong results and crashes in core cells are fixed;
  last code changes 12-21. **R1 ships when two testing rounds in a row find no wrong result in
  a core cell.** Round 15 (testers P, Q, R) still found six in float32 / float64 cells (Q1-Q6,
  VERIFY 210-215): all fixed since, so the count starts again at the next round.
- Session 18 applied every drafted fix (batches 1-4), the three speed designs, and ran rounds
  4-15 (testers A-R); every wrong value they found in a core cell is fixed except 192's
  matrix-matrix part (below). CI green through 948b91c; 8f5c9ea was pushed at handover (check
  its run).

## 3. Next, in order
1. **CI** on 8f5c9ea and later (red first).
2. **Wrong values still open** (core cells first):
   - **192 (rest)**: a structural zero times inf / nan in a matrix-matrix product: `D @ X`
     (dense X with inf), `T @ T` from n = 128 (BLAS path), `matrix_power`, triangular / causal /
     antisymmetric `@` dense. The matrix-vector rule (`nonfinite_product`, LinearAlgebra.cpp)
     is the model: skip structural terms where the other operand is non-finite.
   - **220 (hang)**: with 2+ threads, `os.fork()` or interpreter exit while another thread is in
     a BLAS / LAPACK call deadlocks (NumPy does not). Look at the thread pool's / OpenBLAS's
     fork handlers (pthread_atfork) and at exit-time joins. Repros in the session scratchpad
     (testR/r4_fork_min.py, r5_daemon_exit.py); copy them into the test before relying on it.
   - **221**: `pc.load` during a concurrent `pc.save` of the same path fails ~2% (load opens the
     path twice: header, payload). Open once and read both from that descriptor.
   - 214's `C + C.T` route (`(C + C.T) * T` 0 where NumPy gives nan: the closure-pair kernel
     treats its diagonal as structural; no page says it is).
3. **Class drops and one-liners**: 196, 198 (a scalar that changes dtype drops the class),
   201, 191, 185's remainder, 219, 224, P's 202-209 (messages and argument checks).
4. **Speed**: 218 (`bool + bool` 8.7x NumPy on one thread), 189, 190, 59, 60.
5. **Another testing round** (snap10 from HEAD): new seeds, sizes and scopes; matrix-matrix
   products with inf / nan, out-of-RAM sizes, the bindings' error paths, fork / threads again.
6. `python -m tests.atlas.large` and `pytest tests/scale` after the kernel changes.

## 4. Windows: compile and run the gates (VS 2022 and VS 18) for session 18's C++
New or changed since the last Windows build: `adopt_storage` (PersistentObject), the vector
setitem through the matrix path (bind_vector.cpp: dot / matmul with transposed vectors),
`stored_magnitudes` / `view_leaves_range` (Reductions.cpp), `factors_in_range`
(DerivedAlgebra.hpp), `nonfinite_product` / `structural_position` and the matmul guards
(LinearAlgebra.cpp), identity products by value bounds, the CpuSolver norm fallback, the
ScalarOps antisymmetric zeroing, fold guard and `weak_scalar_rounded`, `identity_as`
(Conversions.cpp), the ellipsis in matrix_indexing.hpp, `weak_scalar` (numpy_import.hpp),
the symmetric-pair compare via `view_value` (CompareKernels.hpp: several units), the
`hermitian_diagonal` rule (ViewValue.hpp: every unit). Earlier
session-18 items not yet built there: fast_subscript.hpp, Gather.cpp, MemoryMapper, the
complex `sum(axis)`, the solve changes, the transpose binding / PyIndex, the Hermitian
ScalarKernels / CpuElementwiseKernels changes. Known Windows items: the wheel-only complex64
astype failure, the flaky element-access timing test, inv's slowdown under the reserve.

## 5. Questions for the maintainer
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
Linux (8f5c9ea): engine shards all passed (~7,950 tests), lazy off passed, atlas 48. Run them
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
