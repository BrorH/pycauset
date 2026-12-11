# Repo-health code review (2026-12-11)

The brief is `review/HANDOFF_CODE_REVIEW.md` at the tag `review-archive`. Part A is how the project is run (the maintainer's
second question, answered first because it is the one only they can act on). Part B is the code,
area by area: findings, the evidence, and what was done or is proposed.

How the review ran: a script built the inventory (`review/codereview/inventory.py`, output
`INVENTORY.tsv`: every tracked file with its lines, last commit and how many files name it); one
reviewer per area read its code whole; a second agent, given only the claims, tried to refute each
one; the session judged what was left and made the changes, one area at a time, gates before each
commit.

---

## Part A. How we work: does it hold up?

### Verdict
The markdown system carried R1: 24 sessions, two machines and a cloud VM, 1,218 commits, and no
session lost the thread. What made it work should stay: **one governing page** (R1.md) that wins
over everything else, **a decisions list** of one-liners, **a handoff rewritten (not appended)
each session**, gates before every commit and a regression test with every fix.

It will not carry R2 as it is. It has grown into a system that is cheap to write and expensive to
read, and it mixes three different things in the same files:

| kind | what it is | where it lives today | what it should be |
|---|---|---|---|
| **state** | what is open, what is in focus, what is done | R1.md §6 queue, R2.md §1, NEXT.md §3-§5, VERIFY.md "open" / "after R1" rows, FINDINGS.md statuses | one list with statuses, that a human and an agent can query |
| **rules** | how work is done | CLAUDE.md, NEXT.md §6-§8, review/README.md, protocols, 15 memory files | short prose for judgement; **enforced** where the rule is checkable |
| **history** | what happened and why | LOG.md, FINDINGS.md, VERIFY.md fixed rows, PLAN.md, areas/, drafts/, verify_repro/ | git (commits, tags) plus the decisions list |

The evidence that it is at its limit:
- **Volume.** `review/` is 370 of the repo's 1,006 tracked files and about 1 MB of markdown:
  LOG.md 452 KB, VERIFY.md 242 KB, FINDINGS.md 157 KB, PLAN.md 63 KB, R1.md 48 KB. A session that
  follows NEXT.md's reading order reads CLAUDE.md, all of R1.md, NEXT.md, ten VERIFY rows and a
  LOG section before doing anything: tokens every time, and the more there is the more an agent
  skims. No human can oversee it either: there is no page that shows "what is open" at a glance.
- **Two issue logs and three queues.** FINDINGS.md (F-ids, the first weeks) and VERIFY.md
  (numbered rows, since 12-05) both record defects; the open work is spread over R1.md §6, R2.md,
  NEXT.md §3's "after R1" list (20 VERIFY numbers retyped by hand) and VERIFY's statuses. The same
  item's state is written in up to three places, which is how they drift.
- **Rules that decay.** review/README.md still says "every issue gets an F-id in FINDINGS.md" and
  "log every session in LOG.md": the first was silently replaced by VERIFY.md. Rules in prose are
  only as good as the agent's reading of them that day, and the memory notes exist because some
  of them were not followed ("never end a turn to wait", "push without asking", "never open a
  plot window").
- **Nothing is enforced by the tooling.** The repo has no `.claude/` folder: no hooks, no skills,
  no project settings. The gates, the push rule, the "no session numbers in comments" rule, the
  Windows identifier rules and NEXT.md's 160-line cap are all honour-system.
- **Session leftovers stay forever.** `review/drafts/` (165 drafted patches of 12-05, applied or
  superseded since) and `review/verify_repro/` (139 reproducer scripts) are working files of single
  sessions, kept in the tracked tree.

### Why it grew, and what stops it growing again
The maintainer's objection is the right one: "short prose for judgement, enforced where
checkable" was the intention in November too. The pile did not come from a bad format; it came
from three habits, and moving to GitHub fixes none of them on its own:
1. **Every failure added a rule, nothing ever removed one.** A missed step became a line in
   CLAUDE.md, NEXT.md or a memory note; writing is cheap for an agent and no one owned deleting.
2. **Agents record rather than check.** An agent that cannot make a rule stick writes it down
   more emphatically. Prose rules compete for the next agent's attention, and lose as they grow.
3. **No budget.** No file had a size limit an agent could hit, so nothing forced a trade-off.

What changes that, whatever the tracker:
- **Budgets enforced by CI**: CLAUDE.md, NEXT.md and the memory index have line caps; CI fails a
  push that exceeds them. Adding a rule then means removing or merging one.
- **Each rule is checked or justified**: a rule a script can test becomes the script (hook or CI
  check) and leaves the prose; a rule that needs judgement carries one line of why.
- **A pruning step at each milestone** (an `/end-milestone` skill): delete rules that no check
  or recent mistake supports, close stale issues, tag the milestone.
- **History by commits and tags only**: no log file; commit messages say what and why, a tag
  per milestone; `git log` is the history.
- **One screen for the maintainer**: a generated health summary (open items by focus, CI
  state, the rule and budget counts) so drift is visible without reading anything else.

This keeps the upkeep invisible to the maintainer, which is what they asked for, without making
it unsupervised: the summary is where they would notice the pile growing back.

### What I recommend
**1. One tracker for state: GitHub Issues + a Projects board.** Free (the repo is public), already
where CI, commits and pushes live, and every session already has `gh`. An agent runs
`gh issue create / list / edit / close` and `gh project item-edit`; the maintainer gets a web
board (and the GitHub phone app) with columns such as *Now / Next / After R1 / R2 / Done*,
labels per area and kind, milestones R1 and R2, and every issue linked to the commits and CI
runs that closed it. That is the project manager's view the brief asks for, and it costs nothing.
One setup step only the maintainer can do: `gh auth refresh -s project` (the token lacks the
`project` scope today).

Considered and not preferred (prices checked 2026-12-11):
- **Backlog.md** (MIT, free; tasks as markdown files in the repo, a CLI, an MCP connector, a local
  web board). The closest fit to "agents are workers in a workflow", and it keeps everything in
  the repo. Against it here: its board runs as a local server on one machine, while this project
  is worked from the Windows PC, a laptop and a Linux VM; task files edited by parallel sessions
  conflict in git; one more tool to install everywhere. Worth a 30-minute trial only if the
  maintainer wants the tracker offline and inside the repo.
- **beads** (MIT): a dependency-graph tracker for agents; no first-party GUI and a storage rewrite
  in progress. More machinery than a solo project needs.
- **Linear**: the nicest GUI, but the free plan stops at 250 issues and paid is $10 a user a month;
  a second source of truth outside GitHub. Nothing it adds pays for that.

Nothing beats the baseline for this project. The bigger win is not the tracker anyway, it is 2-4:

**2. Rules that can be checked are checked, not written down.**
- A **SessionStart hook** (`.claude/settings.json` + a short script) that prints the branch, the
  last commits, whether origin/main moved, the last CI result and the open *Now* items from the
  tracker. It replaces "read these five files in this order".
- A **PreToolUse hook on `git push`**: refuse unless `origin/main` is an ancestor and no sanitizer
  run is in progress (NEXT.md §6 today).
- **CI checks** for the rules in CLAUDE.md that a grep can see: no `__int128`, no identifiers
  `small` / `near` / `far`, no "session N" / "VERIFY N" in source comments, the stub and the API
  pages regenerated (`gen_stub.py --check` exists; add `gen_api_docs.py`), NEXT.md under its cap.
- **Skills** for the repeated procedures: `/gates` (NEXT.md §7), `/windows-build`, `/end-session`
  (update the tracker, write the handoff, push, look at CI), `/add-op` (a checklist pointing at
  Adding Operations.md).

**3. History goes to git.** At R1's end: tag `r1`, then remove from the tree what is history and
nothing else: LOG.md, FINDINGS.md, PLAN.md, INVENTORY.md, TESTS.md, DEADCODE.md + deadcode/,
BASELINE.md, RESTRUCTURE.md, areas/, drafts/, verify_repro/, WINDOWS_RUN.md (its rules are already
in CLAUDE.md), ARCHITECTURE.md (a one-line pointer). They stay one `git show r1:review/...` away.
VERIFY.md's open and "after R1" rows become issues; the file goes with the rest.

**4. What stays as files:** CLAUDE.md (short: the rules that need judgement), R2.md (the plan:
what and why, plus its decisions list, newest first), the feature specs, the protocols and the
architecture map in `documentation/`, TESTERS.md, the maintainer's test notes. NEXT.md shrinks to
what a hook cannot generate (machine notes, open questions for the maintainer) or disappears into
the hook and the board.

**When:** at the start of R2, not in R1's last two weeks: R1 can finish on the current system. All of this is the maintainer's decision; nothing
is set up yet.

---

## Part B. The code

171 findings over nine areas; the checkers confirmed 75 fully, 52 in part and refuted 1 (the
rest were notes). Everything below the line "applied" is in the commits of 2026-12-11/12; the
full list with each claim, its evidence and the checker's verdict is
`review/codereview/findings.json` (ids such as `core-3` are its keys).

### Overall
The code is in good health for its age. No area has a wrong result in a core workload; the two
wrong results found (a determinant, below) are edge cases. The debt is of four kinds, in order of
size:
1. **Comments that narrate history**: about 700 lines across the tree name sessions, rounds,
   VERIFY rows or F-ids, or describe what the code used to do. The rule against it existed; nothing
   checked it. Cleaned outside `tests/engine/test_regressions.py` (see "deferred").
2. **Leftovers of removed designs**: the GPU path (an NVTX header, the pinned-memory API, CUDA
   comments, CI steps installing system OpenBLAS / LAPACK / gfortran, macOS OpenMP settings), the
   memory-hint API that accepted five patterns and acted on two, the storage-tier dtype branches
   left in kernels after the two-tier change, unreachable fallbacks.
3. **Big files** that hold several families: `LinearAlgebra.cpp` (4,100 lines, six families),
   `test_regressions.py` (15,600 lines, 739 tests), `compute.py` (2,400 lines, 85% docstrings over
   one-line forwarders), `Reductions.cpp`, `Conversions.cpp`, `CpuSolverMatvec.cpp`.
4. **Placement**: a few things in the wrong file (the linear-algebra bindings in
   `bind_matrix.cpp`, `compute_k_matrix` in `Decompositions.cpp` outside the namespace, the thread
   budget in `CpuMatmul.cpp`, `Eigen.hpp` holding the determinant).

### Bugs found (fixed; each regression test fails on the old build and passes on the new)
- `pc.det` returned nan for a matrix whose LU pivots hold an inf and a zero; NumPy gives 0.0
  (classes-1 / mathA-1; open since an earlier pass).
- Ctrl-C did nothing while a sprinkle drew and sorted its points (the abort check ran on a worker
  thread where it cannot see the signal) (core-12). No test catches it at a safe size: below
  n = 10^6 that phase takes milliseconds; the existing sprinkle Ctrl-C test still passes.
- `pc.set_backing_dir` onto a file switched the engine's storage root before the Python side
  failed, leaving the two disagreeing (python-1).
- `validate_causal_matrix` exported the whole n x n matrix to NumPy to report one violation, so a
  large invalid input raised MemoryError instead of the intended ValueError (python-2).
- `CausalSet(spacetime=...)` accepted any object with a `volume` and then died with an
  AttributeError (python-3).
- A strided memory hint with stride 0 looped on one offset (core-3; the hint API is removed).
- `UnitVector`, `set`, `get_diagonal`, `set_diagonal` parsed sizes and indices differently from
  their siblings (`UnitVector(True, 0)` worked; `m.set(1.0, 0, 1)` gave pybind's signature dump)
  (bindings-9).
- Two test-side defects: a block-matrix test turned every exception into a skip, so a regression
  in complex block products would have passed as skipped (tests-11); a load test's assertion was
  always true (tests-12).

### Proposed, not done now (with the reason)
The large splits are proposed for the start of R2, not done in R1's last days: R2 rewrites the
operator layer (R2.md §3.2), and splitting `LinearAlgebra.cpp` or `compute.py` now would be
churn that the rewrite throws away. The test file split waits for the tracker move (Part A),
because its 341 VERIFY-row comments are the tests' only link to their records today.

| id | what | why later |
|---|---|---|
| mathA-2 | split `LinearAlgebra.cpp` by family (element-wise; dot / norm / cross / outer; matvec; matmul; lazy products; non-finite rules) with a shared internal header; measure each unit's compile RAM | R2 rewrites this layer |
| mathA-6, classes-8 | drop the never-used `result_file` / `saveas` parameter threaded through about 114 places | same; touches every entry |
| mathA-11 | one function for the integer range / dtype choice pasted at five sites | with the split |
| mathA-13, mathA-14 | norms and eigenproblems out of `Decompositions.cpp`; `compute_k_matrix` into `CausalMatrix.cpp` inside the namespace | with the split |
| mathB-10, mathB-11 | `Conversions.cpp` -> structure checks + `window_copy` to Gather; `Reductions.cpp` -> sums / extremes | R2 |
| mathB-3 | the 16 ScalarKernels units now compile in 0.4-0.6 GB each: the uint and dense / structured splits no longer pay; merge after measuring | build-only change, measure first |
| kernels-12, 13, 14 | `binary_op_impl` (640 lines, nine kernels) as nine functions; `CpuSolverMatvec.cpp` by family; dense solvers all in `CpuLinalg.cpp` | R2; compile memory to re-measure |
| kernels-15 | typed `blas::gemm<T>` / `trsm<T>` wrappers for the 15 hand-written four-dtype ladders | when those kernels are next touched |
| kernels-11 | two code paths for dense plain element-wise ops (`try_fast_simd` and the generic loop) | a speed trade: the maintainer's call, after timing on both compilers |
| bindings-5, 7 | linear-algebra bindings into a `bind_linalg.cpp`; `bind_core.cpp` into core / persistence / diagnostics | cosmetic |
| bindings-6 | split `matrix_indexing.hpp` (1,431 lines, inline) into cold parts in a .cpp | hot path: benchmark `A[i, j]` first |
| python-4, 5, 10 | `compute.py` by family; drop the `OpsDeps` bundle threaded through 60 signatures (nothing substitutes it); `_save_blockmatrix` to reuse the header helpers | R2 |
| python-8 | fold one-user modules (`native_threshold.py`, `native.py`, `runtime.py`, ...) into their user | with python-4 |
| tests-1, 3, 6, 8 | split `test_regressions.py` by subject (timed tests to `test_perf_guards.py`), strip its 341 history comments, move the n >= 20,000 tests out of the default gate | with the tracker move |
| core-13 | `ComputeContext` is a one-method singleton around a stateless `CpuSolver` (35 call sites) | until CUDA's return is decided |
| core-14 | `MatrixTraits.hpp` into `matrix/`, and its second dtype-name table ("float" vs "float64") | changes error texts and temp-file names |
| classes-14, 15, 16 | the antisymmetric-diagonal rule as one predicate in ViewValue.hpp; bit helpers into RawRows.hpp; `cached_when` via `cached_if` | small, low value now |
| tooling-17 | `overrides/main.html`: 400 lines of inline CSS and 300 of JS; mermaid loaded unpinned | docs update |
| tooling-24 | Architecture.md omits most of `_internal/`, the derived-value cache and the top-k solvers | the documentation update (not this review) |

### For the maintainer to decide
**Answered 2026-12-11 (night), done the same night:** 1 (all stale benchmarks, `_vals` / `_vecs`,
the scratch files deleted; the conversion benchmark's two layout rows are in `parity.py`; the
NumPy prototype `block_krylov_prototype.py` deleted too), 2 (mockups/ and the old logos
deleted), 3 (CUDA kept in `experimental/cuda` as a record, unplugged: no CMake option, nothing
in the notices, the shipped docs or the tests), 4 (one spelling: `get_backing_file()`, `get` /
`set` and `get_diagonal` / `set_diagonal` removed from the engine classes; `backing_file` and
indexing remain), 6 (`max` / `min` in `__all__`), 7 (the closed workstream files removed; tag
`review-archive` holds them). 5: keep them all (the maintainer: one function per problem,
`k` picks the solver; the specific solvers stay callable).

1. **Your untracked files** (tooling-1, 2, 3; tests-15). Of the 46 untracked `benchmarks/*.py`,
   38 call API that no longer exists (`pc.cuda`, `FloatMatrix`, `CausalMatrix`, `pc.inverse`,
   `get_total_ram`, `pc.field`, ...) and fail at once; 7 of the other 8 duplicate a tracked
   benchmark or the atlas timing; `benchmark_numpy_conversion.py` is the only one with something
   unique (negative-stride and layout export rows). `_vals` / `_vecs` are leftovers of a fixed bug
   (eig results written to the working folder). `tests/test.py` is an 18-line timer scratch file,
   `tests/python/` only old `__pycache__`. **Proposal:** delete all of them except
   `benchmark_numpy_conversion.py`, whose two rows go into `benchmarks/parity.py`.
2. **`mockups/spacetime_studio_mockup.html`** (tracked, 557 lines, a GUI mockup from August) and
   two unused logo files (`favicon_old.png`, `logo_old.png`): two earlier passes proposed deleting
   them. Keep for R2's GUI ideas, or delete?
3. **`experimental/`** (105 files): `cuda/` does not build against today's engine (headers it
   needs are gone); `physics/` is input for R2. Keep both parked (now with a clear build error),
   or delete `cuda/` and keep `physics/`?
4. **Two spellings of the same thing** (bindings-14): `backing_file` and `get_backing_file()`,
   `get_diagonal(i)` / `set_diagonal(i, v)` next to `A[i, i]`, `get` / `set` next to `A[i, j]`.
   Pre-alpha allows trimming to one.
5. **Overlapping top-k functions** (python-16): `eigvals_arnoldi(a, k)`, `eigvals_skew` /
   `eig_skew` and `eigvals / eigh / eig(a, k=)` all return the k largest eigenpairs. Keep all, or
   keep the `k=` forms only?
6. **`max` / `min`** have API pages but are not in `pc.__all__` (python-11): add them, or note the
   exception in the Public API Contract.
7. **review/ history** (tooling-21 and Part A): `review/drafts/` (165 patches of 12-05, all
   applied or superseded), `verify_repro/`, and the closed workstream files. Proposal in Part A §3.

### Applied (2026-12-11)
One line per finding; the code, its docs and the stub changed together.

**Core**
- core-1: git rm include/pycauset/core/Nvtx.hpp.
- core-4: git rm include/pycauset/core/MemoryHints.hpp (goes with core-3); removed its include from IOAccelerator.hpp, PersistentObject.hpp and tests/test_io_accelerator.cpp.
- core-3: Removed the hint API from core: IOAccelerator::process_hint, prefetch_ranges_impl (both platforms; only process_hint used it), PersistentObject::hint. prefetch/discard kept. test_io_accelerator.cpp ProcessHint* tests removed.
- core-5: IOAccelerator: removed the thought-trail comments (they were in process_hint and discard_impl; the Windows discard comment now states the contract: flush, then offer the pages), dropped the 'background flush' bullet from the class doc.
- core-6: tests/test_io_accelerator.cpp: trimmed to prefetch/discard; added EXPECT_EQ(get_last_io(), 'io.prefetch'/'io.discard') and a check that file data reads back after discard.
- core-2: MemoryGovernor: removed the pinned-memory API (9 methods), the 3 members, the constructor call, compute/apply_dynamic_pinning_budget, the PinnedMemoryBudget gtest and reset_for_testing (it reset only pin state) with its SetUp/TearDown. Class doc now covers ...
- core-7: Removed long_call from LongRun.hpp/.cpp (OperationName and begin_blocking_step are untouched).
- core-8: Removed pool_clear (declaration, definition, header comment line).
- core-9: Removed cblas_sdot, cblas_cdotu_sub and cblas_cdotc_sub from BlasFunctions.def.
- core-10: Deleted the GPU/cudaHostAlloc/ScopedPinner comment paragraphs in both the Windows and POSIX open_file; POSIX code branches left alone.
- core-11: Comment sweep over include/pycauset/{core,causet,compute} and src/{core,causet}: removed VERIFY/round/session/maintainer/date tags and the history clauses (about 25 sites in 18 files; the rg count was 20 VERIFY/round/session hits plus 5 date/maintainer ...
- core-12: Sprinkler: removed AbortCheck and the saveas param from sprinkle and make_coordinates; core::long_run_check_interrupt() now runs per block of drawn points, before the sort and between rounds of rows. Deleted bind_causet.cpp's python_interrupt_pending and ...
- core-15: Moved the access_counter g_enabled/g_count definitions from DebugTrace.cpp to ProcessState.cpp (it now includes AccessCounter.hpp). Also rewrote ProcessState.cpp's header comment without the history.
- core-16: Fixed the request_ram() comment, made read_pressure() const (last_level_ is now mutable atomic; the other state is mutex- or atomic-guarded), dropped the const_cast. The commented-out destructor was in the header and is deleted.
- core-17: PromotionResolver messages now say 'promotion::resolve:' (the real function) instead of 'resolve_promotion:'; StructureResolver::diagonal_is_finite uses is_complex_dtype / is_real_float_dtype. The other direct DataType comparisons there are specific-dtype ...
- core-18: Removed ~ThreadPool, the stop flag, the stopped-pool throw in post() and the stop checks in the worker loop; a comment says the pool is never destroyed. Includes in ParallelUtils.hpp untouched, as instructed.
- core-22: TempBudget refusal text no longer says 'half the free memory': it names the limit as the larger of the operands' own size and a fraction of the free memory; the header comment says the same and mentions set_temp_budget_ram_fraction (default one half).
- kernels-17: ComputeContext.hpp comment trimmed to the present state.
- Skipped: core-15 (lazy_enabled declaration move) (Optional in the task. ScalarUtils.hpp is included widely and moving the declaration to LazyRecipe.hpp risks include breakage that I cannot c)

**Classes and math headers**
- classes-1: determinant_compute: before the non-finite early return, scans pivots; any nan pivot keeps the product's nan, otherwise an exact 0 pivot anywhere returns 0 (inf,0 and 0,inf both give 0 as NumPy); the inf-pivot return stays for the remaining case.
- classes-2: git mv include/pycauset/math/Eigen.hpp -> Determinant.hpp and src/math/Eigen.cpp -> Determinant.cpp; the .cpp include updated.
- classes-4: DenseBitMatrix: removed the undefined elementwise_multiply declaration, the random(n, density, ...) overload (header and .cpp) and the two orphan comments.
- classes-5: DiagonalMatrix.hpp: removed the three protected constructors and `protected:`; dropped `virtual` from set, set_diagonal, get_diagonal, get.
- classes-6: LinearAlgebra.hpp: removed the pending_product declaration, the unused TriangularMatrix forward declaration and the empty 'Scalar operations on vectors' heading. compute_k_matrix namespace left as is, per the task.
- classes-7: Operand::converted() removed from Normaliser.hpp.
- classes-9: MatrixBase.hpp: removed the 'Phase 4.3: Spill Mechanism' stub, reworded the 'planned derived-value cache' and RESTRUCTURE.md comments, merged the clone-helper doc into one block with a line per helper, replaced <iostream> with <stdexcept> (every file using ...
- classes-10: Stripped VERIFY rows, round tags, maintainer-decision tags and N.5.6 from ViewValue.hpp, DerivedAlgebra.hpp, Reductions.hpp, ScalarOps.hpp, ValueBounds.hpp, SymmetricMatrix.hpp, TriangularMatrix.hpp, src/matrix/TriangularMatrix.cpp, ...
- classes-11: Removed timings and past-state wording from BitClosureMatrix.hpp, Gather.hpp, RawRows.hpp, TileRead.hpp, ViewRead.hpp, ViewValue.hpp, Compare.hpp (the 'Comparisons were missing' sentence is gone). Kept 'cost 9 ns an element' in ViewValue.hpp:20 as the ...
- classes-12: BitClosureMatrix.hpp: exact_int_reader comment now names view_value; int_scale_view mentions reworded to state the contract; LAZY.md / DERIVED_CACHE.md / RESTRUCTURE.md section references removed from BitClosureMatrix.hpp, MatrixBase.hpp, ...
- classes-13: ViewRead.hpp block now says it holds the typed readers and points to math/ViewValue.hpp for the view rule; ViewValue.hpp points to ViewRead.hpp for typed readers. ViewValue.hpp stays the one definition, as CLAUDE.md says.
- classes-17: Removed only the vector/DenseVector.hpp include from DenseMatrix.hpp. Other includers left alone.

**Math layer A**
- mathA-4: Removed the pending_product() definition from LinearAlgebra.cpp; no helper became dead. The header declaration is left to the classes fixer.
- mathA-5: Deleted the unreachable second TRIANGULAR pack_as branch in inverse_compute. Rewrote the comment above inverse in the present tense: lapack_dtype, ?trtri for an upper triangle, no timing or section references. Reworded the ?trtri comment in the body.
- mathA-7: Moved or merged the nine misplaced doc blocks in LinearAlgebra.cpp. (1) The elementwise_entry spec now sits on its definition and the value-bounds paragraph on bounded_elementwise; the forward declaration has a one-line comment. (2) The cross_product ...
- mathA-8: Rewrote every comment in LinearAlgebra.cpp that named a VERIFY row, round, F1.4b or N.1b id, or the maintainer, or narrated old behaviour ('Replaces ...', 'It was ...', 'They went to ...'). They are now present-tense statements of the rule and its reason. ...
- mathA-9: Decompositions.cpp: removed the VERIFY 363, 190 and 197 mentions, round 26 and round 28, 'the maintainer', and the 'used to fall back to NumPy' narration. Deleted the MatrixOperations.cpp heading. Rewrote the compute_k_matrix comment, and the DiagonalRule ...
- Skipped: mathA-9 (Eigen.cpp part) (Eigen.cpp is not a file I own. The VERIFY 98 mention, the 'Replaces a kernel that read every element through the virtual accessor' line (lin)

**Math layer B**
- mathB-1: ScalarKernels.hpp header and run_for_result comments now describe one result dtype per unit (float/complex split into dense and structured units); session numbers and stale GB figures removed.
- mathB-2: ScalarKernels.hpp: removed the complex_half branch of convert_in, the float16_t clause in apply_span (is_arithmetic kept), the complex_half clause in real_case and in the has_raw_rows condition, and the constant tri_capable (body kept as a plain if).
- mathB-4: Partial: added the header note in CompareKernels.hpp saying kernels see fast-tier dtypes plus uint64, and fixed the stale complex32 comment above compare_wide_tiles_t. Dead-code removal skipped (see skipped).
- mathB-5: Bitwise.cpp: deleted the unreachable second uint64-with-signed check and its lambda in bitwise_dense (the check at the top of the same function, on the same const da/db, dominates it); the early-out in bitwise_packed stays with a one-line comment.
- mathB-6: Bitwise.cpp: removed the 'Before:' changelog lines and the VERIFY 130 reference.
- mathB-7: Stripped session / round / VERIFY / N.1b / NEXT references and stale timing figures from ScalarOps.cpp, ScalarKernels.hpp, Conversions.cpp, Reductions.cpp, CompareKernels.hpp, Bitwise.cpp, keeping the behavioural reasons. CompareKernels.hpp diagonal_pair_t ...
- mathB-8: ScalarOps.cpp: deleted the first paragraph of the comment before bit_scale_view (the closure-packing step that does not exist).
- mathB-9: ViewReadKernels.hpp: fixed the broken header sentence; moved the patch_structural description above patch_structural and left patch_hermitian with its own diagonal comment. The ViewRead.hpp retitle is not needed (its block already reads 'Typed readers of ...
- mathB-12: Reductions.cpp: one PYCAUSET_SCALAR_INLINE minmax_body<T> holds the loop; minmax_span and minmax_span_avx2 are one-line wrappers (the second keeps __attribute__((target("avx2")))). MSVC lane versions untouched.
- mathB-13: Partial: PYCAUSET_FORCE_INLINE block deleted from ScalarKernels.hpp; apply() uses PYCAUSET_SCALAR_INLINE (its only use). The mirrored unification is skipped (see skipped).
- mathB-14: Partial: removed the duplicate SymmetricMatrix.hpp / TriangularMatrix.hpp includes in Conversions.cpp. ScalarKernels.hpp includes left as they are (see skipped).
- mathB-18: Conversions.cpp: 'The one conversion.' comment in present tense; history sentences (VERIFY 127, 5 s at n = 30,000, 'was written out dense') rewritten as present behaviour; dependent_on moved into the anonymous namespace next to pack_as, its only user.
- Skipped: mathB-4 (code removal) (I could not prove that no kernel entry sees FLOAT16 or UINT8/16/32 without a build and an atlas run, and the checker said so too. The guards); mathB-13 (mirrored) (Compare.hpp is another owner's file, and Compare.cpp does not include CompareKernels.hpp. Using a shared mirrored() from my files without th); mathB-14 (ScalarKernels.hpp includes) (Which includes are unused was not proven, and ScalarOps.cpp and the 16 units may rely on them transitively. This needs a compile of one unit); mathB-15 (code) (The half-precision paths stay, as the task says to record the status only. See doc_changes.)

**CPU kernels**
- kernels-1: CpuMatmul.cpp: removed the unreachable float/double OpenBLAS fallback block, the unused checked_add_int64, the (void) one/zero variables, the stale attempt_direct_path and 'Specializations' comments. The scalar loop is kept (it serves complex with a ...
- kernels-2: WorkEstimate.cpp: removed the Gemm and Inverse kFirstFactor rows; the array is now a plain C array with a static_assert against Work::Count, so a header that still has the two enum values fails to compile instead of shifting every factor. Header edit is in ...
- kernels-3: CpuIterative.cpp: removed MatVecOperator's unused solver_ member and constructor parameter; call is now MatVecOperator mv(a, op).
- kernels-4: CpuLinalg.cpp: removed the ignored uplo parameter from CpuSolver::eigh and eigvalsh and added a comment that the lower triangle is read. Header and Decompositions.cpp edits are in cross_area_edits.
- kernels-5: Removed VERIFY / round / session / LAZY.md / review-id references and before/after timings or 'it was' history from BlasGuard.cpp, CpuElementwiseKernels.hpp, CpuIterative.cpp, CpuLinalg.cpp, CpuMatmul.cpp, CpuSolver.cpp, CpuSolverMatvec.cpp, ...
- kernels-6: Rewrote the CpuIterative.cpp header (eig_topk, eigvals_arnoldi forwarder, dense skew solvers) and the CpuBlockKrylov.cpp header (the solver eig_topk calls). Moved the block_krylov_schur doc comment onto block_krylov_schur and gave block_krylov_subspace its ...
- kernels-7: CpuLinalg.cpp: header reduced to the kernel contract. The NumPy-fallback history sentence, the 'it was RuntimeError' aside and the VERIFY 364 / 70 asides are gone.
- kernels-8: Removed includes whose identifiers do not occur in the file: <iostream>, <random>, <filesystem>, <functional> from CpuSolver, CpuSolverMatvec, CpuIterative, CpuMatmul and CpuElementwiseKernels; <optional>, <array> from CpuSolver; <optional>, <array>, ...
- kernels-10: CpuSolver.cpp frobenius_norm: the per-tile new T[] buffer is now a core::PoolScratch<T>, with #include core/BufferPool.hpp added. No timing run (no build allowed).
- kernels-18: Moved set_num_threads and init_thread_budget from CpuMatmul.cpp to BlasGuard.cpp, outside the _WIN32 guard. Added includes of core/ParallelUtils.hpp and a header-comment line. Removed the 'used to' history from their comment.
- nvtx-memoryhints-eigen: Removed every include of core/Nvtx.hpp, core/MemoryHints.hpp and math/Eigen.hpp and both NVTX_RANGE lines from src/compute/cpu. Grep confirmed no use of AccessPattern or MemoryHint in these files. CpuIterative.cpp and CpuBlockKrylov.cpp still include ...

**Bindings**
- bindings-1: Deleted DenseVectorBufferState and u64_to_py_ssize from bind_vector.cpp. Not done: `slice_shape` and the redundant `element_set` declaration in matrix_indexing.hpp, and the comment move to `setitem_elementwise` (not reached; listed in notes).
- bindings-2: Removed the native VectorBase __repr__ / __str__ bindings and the <sstream> include. The stub needs regenerating.
- bindings-3: Removed the MatrixBase._storage_version method binding; fixed the comment above _io_prefetch. The three causet.py calls belong to the python fixer.
- bindings-4: Removed the can_fit_in_ram binding from MemoryGovernor and kept get_total_system_ram, as instructed.
- bindings-6: Rewrote the false matrix_indexing.hpp header comment, removed the unneeded Eigen.hpp and binding_warnings.hpp includes, and removed the duplicate ObjectFactory.hpp and <limits> includes. Did not split the header.
- bindings-8: Folded warn_with_category into numpy_import.hpp as an inline function in pycauset_bindings (category name required). Deleted binding_warnings.{hpp,cpp} with git rm and removed the binding_warnings.hpp includes. Removed warn_product; callers use ...
- bindings-9: UnitVector now takes SizeArg for n and a py::object index_arg for active_index. MatrixBase.set, VectorBase.set, DiagonalMatrix.get_diagonal and set_diagonal take py::object and use index_arg. Test supplied under regression_tests.
- bindings-10: The two bullets for Warnings & Exceptions.md and the Sprinkler.hpp comment fix are listed under doc_changes and cross_area_edits.
- bindings-11: Stripped VERIFY, session and round numbers and retired-behaviour narration from comments in bind_vector.cpp, matrix_indexing.hpp, numpy_import.hpp, bind_core.cpp, bind_matrix.cpp, bindings.cpp, element_conversion.hpp, numpy_export_guard.hpp, ...
- bindings-12: Fixed items (a) to (g): the matrix_arith comment moved to matrix_arith, the _storage_version/_io_prefetch comment fixed, the stale '(matmul / eig ... gone.)' note removed, the bind_core comments re-placed (_blas_info, _debug_resolve_promotion), the ...
- bindings-13: Extracted vector_row_key() in bind_vector.cpp and used it from vector_key and vector_setitem_as_row.
- bindings-15: Moved the export guard into pycauset_bindings, removed its forward declarations and duplicate `namespace py`, and made it include bindings_common.hpp. warn_with_category is also in pycauset_bindings. Removed the duplicate `namespace py` from bind_math.cpp. ...
- core-3 consequence: Removed the AccessPattern and MemoryHint bindings and the MemoryHints.hpp include from bind_core.cpp, and the MatrixBase.hint binding from bind_matrix.cpp. Done on the assumption that core-3 deletes the hint API; if it does not, the include and bindings ...
- Skipped: bindings-1 (part) (matrix_indexing.hpp `slice_shape` removal, the redundant `element_set` declaration at the old line 837 and moving the comment to `setitem_el); bindings-13 (poller) (bind_causet.cpp no longer has its own python_interrupt_pending (the core fixer already removed it), so nothing needs exposing from bindings.); bindings-6 (split) (Splitting the header was optional, and the task file says not to split it.); bindings-12 (h) (The checker found the bindings_common.hpp comment is not an orphan.)

**Python package**
- python-1: set_backing_dir now creates the directory (_runtime.set_storage_root) before calling native._set_storage_root and returns the resolved path; a bad path raises with the engine and Python still on the old root. Verified against the current build.
- python-2: validate_causal_matrix finds the first transitivity violation by bisecting over engine row sums (bad[lo:mid+1, :]), then exports one row, never the whole n x n matrix. Verified under set_export_max_bytes(100): the ValueError is raised, not MemoryError. ...
- python-3: CausalSet(spacetime=...) now requires isinstance(spacetime, MinkowskiDiamond). The class check ('not the class') runs first in the argument checks so it stays reachable. vis._spacetime_of, getattr and `or []` fallbacks are gone; vis calls ...
- python-6: vector_factory: removed the int-size branch, the max_in_ram_bytes pop, the unexpected-kwargs check and the unused native parameter; it takes storage and max_in_ram_bytes directly. construct.vector passes them. Matrix and causal_matrix_factory left as the ...
- python-7: _unpickle: dtype is required, the 'factor is None' branch and the unused value are gone (factor defaults to 1, conj to False for the non-identity path). persistence.py: checksum message now says 'saved without one, or edited by hand'; 'new' removed from ...
- python-9: Comment sweep over python/pycauset: every VERIFY / round / review/ / LAZY.md / DERIVED_CACHE / 'maintainer' / 'Phase 3' reference removed, plus the clearest 'it was / it raised' history rewritten in the present tense. Also fixed the misplaced formatting.py ...
- python-11: __all__ is one explicit list: today's 111 names minus MemoryHint and AccessPattern (removed with the engine). _INTERNAL_NATIVE_EXPORTS, _extra_exports and the filter loop are gone. No max/min added. Checked: the set equals the old one minus those two names ...
- python-12: dtypes.py defines ALL_DTYPES, FLOAT_DTYPES and INTEGER_DTYPES (frozensets derived from NUMPY_EXPORT). blockmatrix.py imports them under its old private names and drops its three tables; compute.py's _FLOAT_SUM_DTYPES is replaced by the import. ...
- python-14: vis.py: plain top-level plotly imports; try/except and _check_plotly are removed; the redundant CausalSet re-import is removed; a module docstring is added saying the user-facing docs are the plots.py docstrings and that plots.py is the lazy-import layer. ...
- python-15: One-line docstrings added to _method_max, _method_min and _method_diagonal, pointing at pycauset.max / min / diagonal. name_read_only_properties renamed _name_read_only_properties.
- bindings-3 (Python side): causet.py now calls _native._storage_version(self._matrix) in three places (the module function already exists in the old build).
- bindings-4 (Python side): The 'set_storage_root' exclusion is gone with _INTERNAL_NATIVE_EXPORTS; the explicit __all__ names neither it nor MemoryGovernor.
- core-3 (Python side): MemoryHint and AccessPattern are not in the explicit __all__. No other Python use existed.

**Tests**
- tests-2: Rewrote the test_regressions.py docstring to one line (regression tests of fixed bugs, grouped by subject, F-id in the name where one exists), deleted the unused open_bug lambda, reworded tests/README.md. Doc rows listed under doc_changes.
- tests-4: Deleted the two patch-workflow comment blocks (pkg_current checks) in test_regressions.py.
- tests-5: Deleted the unused _int_factor_ref and _wide from tests/atlas/atlas.py (the checker found only these two dead).
- tests-7: Moved the PYCAUSET_LONG 120,000-element test to tests/scale/test_explicit_reads_scale.py (imports _Explicit, _routes, _same, _scans from the engine test; same win32 and PYCAUSET_LONG gates as the scale tier). Marked the Ctrl-C test timed and dropped the ...
- tests-9: Moved eager() into tests/conftest.py and imported it in test_closures.py and test_lazy_products.py. Renamed tests/scale/test_dense_scale.exact to exact_ints. Left _to_np and the other helpers alone as the checker said.
- tests-10: atlas.py docstring now says 'the gate test'. _previously_ok raises RuntimeError on an unreadable snapshot instead of returning an empty set. Added a one-line comment that the empty KNOWN_GAPS / KNOWN_SLOW registries are the mechanism. Removed VERIFY 187 ...
- tests-11: Removed the three skipTest branches in test_dtypes_and_scale.py (the complex tests pass without them) and the has_blockmatrix flag and its five skips in test_eigen_rejection.py. Those tests now assert TypeError, which is what the engine raises ('this ...
- tests-12: Load assertion is now 'err_load == "" or "checking the checksum" in err_load'. Removed the duplicate timed decorator. Added '# must not raise' to test_F136_empty_matrices.
- tests-13: Stripped session / round / VERIFY / PLAN / review references from every test file other than test_regressions.py (regex pass, then hand fixes and capitalisation of docstring openings). Kept measurements that justify thresholds, without round labels.

**Tools, CI, build**
- tooling-5: benchmarks/causal.py: moved the 'Lazy results' paragraph below the two bullets; left the R1.md pointer; also dropped F-012 and 'review 3.15 C-8' from parity.py comments
- tooling-6: tools/README.md rewritten as a file / what / called-from table, with the build.ps1 vs build.sh distinction and a reworded API-surface sentence; build.sh comment no longer cites the removed core library
- tooling-8: CMakeLists.txt: policy-history comment replaced, 9 GB claim fixed (~2.5 GB), duplicate Eigen options and include removed, empty CUDA-options comment removed, binding_warnings.cpp removed, Eigen.cpp renamed to Determinant.cpp, Eigen3::Eigen and ...
- tooling-9: -DENABLE_CUDA=ON now stops with FATAL_ERROR (parked in experimental/cuda, does not build); experimental/cuda CMakeLists header and README updated; the two .cu files include pycauset/math/Determinant.hpp
- tooling-10: Removed the apt installs of libopenblas-dev, liblapacke-dev, gfortran from ci.yml (test job removed step, cpp-tests keeps ninja-build) and asan.yml (step removed)
- tooling-11: wheels.yml macOS block reduced to brew install ccache + deployment target/CC/CXX/PATH (no libomp, openblas, -fopenmp); VERIFY 246 citation removed; Windows arch comment reworded
- tooling-12: asan.yml paths-ignore gains benchmarks/**, demos/**, mockups/**, experimental/**; tools left un-ignored; comment updated
- tooling-13: pyproject.toml: sdist.exclude scripts/ -> experimental/, plotly dropped from test extra, dev = pycauset[test] + ruff, session/archive citation replaced
- tooling-15: Dropped the 18-wheel / ~270 MB figures from check_pypi_release.py and publish.yml; constants left as they are (to re-check against a measured release)
- tooling-19: git rm review/probes/view_semantics_probe.py
- tooling-20: git rm review/scripts/migrate_class_names.py; inventory_table.py left
- tooling-23: Reworded session / VERIFY / F-id / review-id comments in ci.yml, asan.yml, wheels.yml, pyproject.toml, CMakeLists.txt, tools/gen_stub.py, gen_api_docs.py, check_dead_code.py, build.ps1, release.ps1, repair_windows_wheel.py, experimental/cuda/README.md, ...
- tooling-25: demos/README.md says 03 and 04 are the parked field demos; deleted ignored demos/output/04_cylinder.png
