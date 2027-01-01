# Testing & Benchmarks

Box in the engine map: [[internals/engine-map/Runtime and verification|Runtime and verification]] ([[internals/Architecture|Architecture]], section 5.8).

This page documents how to validate correctness and performance.

## Test layers

Run everything with `PYTHONPATH=python python -m pytest -q -p no:cacheprovider` (the
`testpaths` in `pyproject.toml`), plus `PYCAUSET_LAZY=0 ... tests/engine` (lazy results off).
`tests/README.md` holds the per-directory notes.

| Directory | What | Style |
|---|---|---|
| `tests/atlas/` | every op x dtype x structure x view x storage against NumPy; `pytest tests/atlas` is a gate before every commit (the gates are listed below; CI runs it too, in `ci.yml`'s `linux` job on 4 shards with a subset of the past-memory column; the read gate in the full tier only); `python -m tests.atlas.large` checks the same cells at n = 1030 / 386, `python -m tests.atlas.report` writes `documentation/dev/atlas/ATLAS.md` | generated |
| `tests/fuzz/` | the atlas's cells drawn at random, nightly (`.github/workflows/fuzz.yml`): random sides (6-260), seeds, value profiles (full-range integers, wide floats, nan / inf), dtype and structure pairs, every operation of the atlas and every element-wise function and operator ufunc `ufuncs.py` declares; crashes and hangs are findings too. Findings are filed as issues labelled `fuzz`; `python -m tests.fuzz.fuzz --repro SEED/INDEX` replays one, `--minutes M` runs locally | NumPy oracle (the atlas's) |
| `tests/fuzz/expr.py` | whole expressions, nightly beside the fuzz above: programs of up to eight steps over a pool of operands (the atlas's structures and views, rectangular matrices, vectors; values used by two consumers), with operators, element-wise functions, products, casts, slices, stacks, in-place operators and NumPy's surface (`cumsum`, `sort`, `kron`, ...: each drawn from the day `pycauset` has it). Every value is compared with NumPy's function on exact integers or doubles, rounded to the dtype PyCauset gave it; a wrong result is replayed step by step and the finding names the first step that differs. `python -m tests.fuzz.expr --minutes M`, `--repro SEED/INDEX`; open findings are listed in `expr.KNOWN`; `tests/fuzz/test_expr.py` is a fixed 4,000 programs | NumPy oracle, exact arithmetic |
| `tests/fuzz/inplace.py`, `tests/fuzz/stateful.py` | the write routes. `inplace.py`: every element-wise call with `out=` or as `A op= x` against the same call without it (the output a copy of the result, the first operand or the second; the second operand often the first itself, its transpose, a row or a 1x1 window of it); a refused call must leave its operands unchanged. `stateful.py`: up to nine live objects with NumPy mirrors through random views, copies, cached reads, element / slice / mask writes, in-place operators, pickle, save and load, every object compared after every step (`DISK=1`: past the memory). `python -m tests.fuzz.inplace --cases N`, `--repro SEED/INDEX`; `python -m tests.fuzz.stateful FIRST LAST [SIDE]`; open findings are in `inplace.KNOWN`; `tests/fuzz/test_writes.py` is a fixed 3,000 calls and 60 histories | PyCauset's own plain call; NumPy mirrors |
| `tests/linalg_proof/` | the linear algebra proof: backward errors (residuals, orthogonality, the distance of a computed eigenvalue from the spectrum of a nearby matrix) of every solver on 24 families of hard matrices (condition numbers to the dtype's limit, Hilbert, Vandermonde, Kahan, the growth matrix of partial pivoting, bad scaling, clustered and repeated eigenvalues, non-normal, rank-deficient, a causal matrix's C - C^T), in units of n * eps, each against its bound or 4 times SciPy's on the same matrix, at 1, 2 and 4 threads. `python -m tests.linalg_proof.proof` (full, about 20 minutes), `--quick` (CI, in `fuzz.yml`), `pytest tests/linalg_proof` | backward error bounds; SciPy as the yardstick |
| `tests/engine/` | the engine suite, by subject: `test_conformance` (grid), `test_invariants`, `test_regress_*` (fixed bugs, one file per subject, the timed cost bounds in `test_regress_perf_guards`; an F-id in the name where the bug has one), linear algebra, matmul rules, views, scalar ops, bitwise, `test_interop` (NumPy in and out, indexing), `test_storage`, `test_persistence` (container robustness), `test_io_trace`, `test_out_of_core` (forced file backing), `test_warnings`, `test_api_surface`, `test_stress` (fuzzing, threads, leaks), `test_causet` and `test_plots*` (causal sets, sprinkling, plots), `test_doc_snippets` (the code in the guides runs) | NumPy oracle |
| `tests/blockmatrix/` | the BlockMatrix engine class (construction, grids of mixed classes, views, refinement, persistence) | examples |
| `tests/scale/` | not in `testpaths` (minutes, gigabytes): dense work and the R1 workloads at large sizes against NumPy (`test_dense_scale`, `test_workloads_scale`; `PYCAUSET_SCALE=full` for the largest), the machine staying usable on data larger than RAM (`test_memory_safety`, with `PYCAUSET_LONG=1`), and the explicit-read scans of a 120,000-element causal set (a 1 GB file, about a minute; `test_explicit_reads_scale`, with `PYCAUSET_LONG=1`); `python -m pytest tests/scale -q -p no:cacheprovider` | NumPy oracle, measured |
| `tests/*.cpp` | gtest, 10 binaries: MemoryGovernor, IO accelerator, `io::Stored`, `RangeWriter`, CoW, ParallelUtils, the access layout, `StoredRows`, the dtype rules, the 128-bit integer | unit |

**Several processes at once.** `python tools/pytest_shards.py N [pytest arguments]` runs the
suite as N plain pytest processes side by side: process i takes every N-th test of the
collection (`--shard i/N`, an option of `tests/conftest.py`), so files and slow tests are
spread evenly. Tests marked `@pytest.mark.timed` assert a wall-clock bound (an interrupt
arriving within a deadline, a call that must not go element by element); they are left out of
the processes and run afterwards alone. A new test with a deadline gets the mark. The
sanitizer workflow (`.github/workflows/asan.yml`: ASan + UBSan, `-O2 -g1`, three compiles at
a time, a compiler cache) runs its tests this way with N = 4; pytest-xdist is not used there,
because a sanitizer report goes to the failing process's own stderr and ends the process.
Each process runs the engine on two threads there (`OPENBLAS_NUM_THREADS=2`, which the engine
reads for its own count as well), so the parallel loops are sanitized too. A test that changes
a process-wide setting (the thread count, the memory limit, lazy evaluation) restores it:
tests after it must not depend on which test ran before.
Pull requests do not run it: the batch benchmark (`batch-bench.yml`) calls it on r2 every 5
merged PRs, next to CI, and a failure opens a `batch-ci-failure` issue listing those PRs. It
does not start for a push to main that changes only prose (`documentation/`, Markdown files) or
another workflow. CI has two tiers, chosen by a small `scope` job in `ci.yml`. **Every push
to a pull request**: ruff and the other lint checks, the documentation build and, when the PR
changes code, the build and **the tests its changed paths can affect**, and the RAM test
(`tools/select_tests.py`: for a change to the engine, the build or the package's core, the whole
engine suite and the atlas on Linux and the platform tests, files, mapping, memory, threads and
processes, on Windows; for a test file, that file; for the causal-set and order code, the plots,
a tool or a benchmark, that area's tests; plus three smoke files; an unknown path counts as an
engine change). **The
batch** (r2, every 5 merged PRs, through `batch-bench.yml`) **and a PR labelled `full-ci`**:
the whole suite on both systems with the atlas, plus the read gate, the suites with lazy results disabled, the parity report and
the C++ unit tests on Linux and Windows, and a compile with Visual Studio 2022 (together ~70 of the ~155 runner minutes a push took, when about 20 threads
pushed to 40 PRs and runs queued for an hour). Add the label when a PR that changes what those gates measure (the read path, lazy evaluation, the
core's C++ units) is ready to merge: the full tier starts at once on the commit that is there, `tests` waits for
it, and every later push runs it again until the PR merges or the label is taken off. So a green on a
labelled PR is always the full tier's. (Until 2027-01-01 it counted for one push, and a fix pushed after it
was nearly merged on the per-PR tier three times in a day.) Not earlier than that: on 2026-12-23 it sat on
25 of 62 open PRs and brought the old load back. The
engine jobs do not run for a draft (they run when it is marked ready), or for a PR changing only
`documentation/`, Markdown, `mkdocs.yml`, `requirements-docs.txt`, `overrides/` or
`benchmarks/db/`. **A PR stacked on another branch is tested at once**, merged into its parent, and
judged when its base becomes r2 or `main`. If its code is then, file for file, what those tests ran on (the
benchmark database aside), with the same tests chosen, that result counts and nothing runs again: a run that passes
leaves the sum of its code as the commit status `tested-code`, which `scope` looks for. So bring a stacked
PR up to its parent's last commit before the parent merges. The commit status **`tests`** gives the test jobs' result under one
fixed name, which r2's ruleset requires: pending while they run, red when `scope` or a test job failed or was
cancelled, green when they passed or no engine change skipped them. A draft or a PR whose base is another branch gets no
status and stays blocked. An edit of a PR's title or text, or any other label, runs nothing and leaves the status as it is
(a status belongs to the commit; a check run would be hidden by the edit's newer, empty run). A newer push to a pull request cancels its older runs in every PR
workflow except the batch benchmark. CI's Linux and Windows test jobs (`ci.yml`) keep a
compiler cache too (ccache; sccache with Ninja in the MSVC environment on Windows), so a push
that changes a few sources recompiles those. Only r2 saves it: every push to r2 runs `ci.yml` as a
build alone on both systems, and pull requests restore that cache and never save their own (a
PR's cache is visible to that PR only and crowded r2's out of the store: 7-12% hits on
2026-12-25); the wheels workflow builds through pip's isolated
build, as a user would. A pull request's Windows build is compiled on the maintainer's PC while
that is on and free, and tested on GitHub's runner, which compiles it itself otherwise; the PC runs the
same tests too, as a check that is shown and not required (`tools/pc_runner/README.md`). GitHub's Windows
compile is spread over four machines (`windows-share`, `tools/compile_share.py`) when a change reaches many units,
and `windows` tests the wheel of `windows-build` in thirds, as on Linux; there the suite with lazy results disabled runs in
the batch alone, not for `full-ci` (its failures were Linux's too). On Linux
one job compiles the wheel (`linux-build`) and the jobs of `linux` test it side by side, each on a
machine of its own: the engine suite in thirds (`--shard`), the atlas with the RAM test, the I/O
column in two halves (`io-verdict` judges them together) and, in the full tier, the read gate in thirds (judged there too) and the
suite with lazy results disabled in two halves. `scope`'s `linux_parts` is that list; a new Linux
check joins a part there, and a part that has become the longest is split further. A narrow selection
runs on one machine.
There is no macOS job (macOS is not supported yet).

**The gates before every commit** (CI runs `testpaths` with `-m "not timed"` only, so these are
run locally; in the background, each step's output in its own file, and never while building):

```
PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine tests/blockmatrix -q -p no:cacheprovider
PYCAUSET_LAZY=0 PYTHONPATH=python python tools/pytest_shards.py 4 tests/engine -q -p no:cacheprovider
PYTHONPATH=python python tools/pytest_shards.py 4 tests/atlas -q -p no:cacheprovider
ruff check $(git ls-files python tests benchmarks tools | grep '\.py$')
PYTHONPATH=python python tools/gen_stub.py --check
NO_MKDOCS_2_WARNING=1 mkdocs build --strict      # never -q
```

The full list, with which of them CI runs (the atlas on every push; on three dtypes against its
snapshot, the read gate, in the batch and on `full-ci` PRs) and which it does not (the speed gate, the read gate's other dtypes), is the one in [[project/protocols/Adding Operations|Adding Operations]] §6; every
other page that lists gates (Contributing, Adding Types, `CLAUDE.md`) points to it or is a part of it.

**Adding a gate.** A check of the tree goes in `tools/check_<what>.py` with a row in
`tools/README.md`, and runs in CI: in `ci.yml`'s lint job when it fails the PR, in `pr-rules.yml`
when it reads the diff (that workflow also opens a `rule-violation` issue naming the PR). Add it to
Adding Operations §6 with its CI column. **Adding a suite directory**: put it in `pyproject.toml`'s
`testpaths` (CI, the sanitizers and the wheel test `tools/test_wheel.py` all run `testpaths`) and
in the table above; a suite outside `testpaths` (the atlas, `tests/scale`) needs its own CI step
or is local, and says so.

On a desktop machine in use, run them one process at a time (`python -m pytest ...` instead of
`pytest_shards.py 4`): four suites side by side once saturated a Windows PC's disk and froze it.

The old `tests/python/` suite is retired (by coverage); the analysis tools are in git:
`git show review-archive:review/scripts/retire_analysis.py` and `cpp_retire_analysis.py`.

## Benchmarks

`BENCHMARKS.md` (repository root) lists the scripts and the current numbers, and describes the
benchmark database (`benchmarks/db/`, written through `benchmarks/benchdb.py`): every run of
every script is recorded there with its machine, commit, date and profile. The two that
matter most: `python benchmarks/parity.py` (headline ops; CI's full tier and the batch run it, report-only) and
`python -m tests.atlas.timing [op ...]` (every atlas cell against NumPy, written to
`documentation/dev/atlas/TIMING.md`). `python -m tests.atlas.cell op structures dtypes views` times chosen
cells the same way and prints the kernels each one ran. Both compute every result (the
derived-value cache is off) but leave each operand's value range remembered, as it is by
default (`_native._keep_value_ranges`): an integer operation's one-time scan of new data is
not in its time; `max` and `min` are that scan and are timed without the memory.

## Protocol

- Correctness first: tests must pass before trusting benchmarks.
- Benchmarks should be run with stable conditions:
  - consistent seeds,
  - clear dtype,
  - documented hardware.

## Link to optimization tracking

The authoritative checklist for dtype/op coverage and readiness gates is:

- `documentation/dev/atlas/ATLAS.md` (operation x dtype x structure x view coverage; `tests/atlas/`)

A new operation enters the atlas (correctness) and its timing (speed) together
([[project/protocols/Adding Operations|Adding Operations]]).

### Stress and safety (`tests/engine/test_stress.py`)

Behaviour coverage cannot see: header fuzzing (random bytes never load), the payload on disk
after `save` (read back with plain file I/O), concurrent create / save / load / delete from
8 threads (verified on Linux; the old suite ran it on Windows only), and repeated 200 MB
allocations that must not accumulate RSS.
