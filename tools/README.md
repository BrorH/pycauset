# tools/

Scripts the build, CI and the maintainer run. `build.ps1` (Windows, pip) and `build.sh` (Linux and
macOS, in-tree CMake) build different things: `build.ps1` is the pip / scikit-build-core install
(`documentation/internals/Build System.md`), `build.sh` configures nothing and only builds
`build/cpp` and copies the module into `python/pycauset`.

| file | what | called from |
|---|---|---|
| `build.ps1` | thin wrapper around the pip build | by hand (Windows) |
| `build.sh` | build every changed source, copy `_pycauset*.so` into `python/pycauset` | by hand; CLAUDE.md |
| `catalog.py` | the bug catalog: `new` (next free number's file), `render` (BUG_CATALOG.md from `documentation/dev/catalog/`), `check`, `adopt` (a branch from before the split) | by hand; `pr-rules.yml` (`check --base`), `catalog.yml` (`render` on r2) |
| `release.ps1` | creates and pushes the next version tag | by hand (`documentation/project/protocols/Release Process.md`) |
| `check_pypi_release.py` | PyPI storage and tag guards before and after a release | `publish.yml` |
| `repair_windows_wheel.py` | Windows wheel repair (copies the BLAS in) | `wheels.yml` |
| `test_wheel.py` | smoke test and suites for an installed wheel | `wheels.yml` |
| `check_dead_code.py` | fails on dead Python code (Skylos) | `ci.yml` lint job |
| `check_dispatch.py` (+ `dispatch_baseline.json`) | fails on a new dtype switch, class question or type branch outside the shared operator layer, or a new kernel family (Adding Operations.md) | `ci.yml` lint job; `pr-rules.yml` |
| `check_doors.py` (+ `doors.json`, `doors_by_hand.tsv`, `doors_planted.cpp`) | the compiler's list of every use of a function that leads around a shared layer (`PYCAUSET_DOOR`), held to `doors.json`; fails on a use that is not there and on a row whose uses are gone (`--update`; `--list [KIND]` shows the places) | `ci.yml`, the job `doors` |
| `check_memory.py` | fails when code outside core/ reads the machine's memory figures, adds raw file I/O, or asks the budget from Python; per-file ratchet `memory_ratchet.json`, only goes down (`--update` in the PR that lowers it) | `ci.yml`, `pr-rules.yml` |
| `check_bypasses.py` | fails when code goes around a shared layer in a new place (a cost, a dtype, a thread, a cache of a routine's own, ...): one rule per way around, counted per file in `bypass_ratchet.json`, only goes down; `--list COUNT [FILE]` shows the places, `--update` lowers | by `check_layers.py` |
| `check_layers.py` | fails when a shared layer is not locked as `layers.json` says, or nothing blocks a new way around it; prints the scorecard of every layer, its locks and counts | `pr-rules.yml` |
| `check_pr_rules.py` | per-PR rules a diff shows: the benchmark database append-only and fed, a migration's net engine line delta | `pr-rules.yml` |
| `check_docs_style.py` | the documentation's style rules | by hand |
| `check_engine_map.py` | fails when the engine map (`documentation/internals/Architecture.md` and its chapters in `engine-map/`) does not name a source file, names one that does not exist, misses a chapter, or when a file starts or stops using a shared layer; `--update` regenerates the map's wiring section | `ci.yml` lint job |
| `explorer/build.py` | builds the engine explorer, the human view of the engine map (a network of the parts, shared-layer health, every routine, the known gaps, and what r2 delivered: merged PRs, bypass counts by day, gaps closed); `--out DIR --prs prs.json` writes `data.json` and copies `explorer/index.html` beside it | by hand |
| `check_isa.py` | instruction-set lint of the built module: no software popcount, every run-time-dispatched kernel copy present and using its instructions (`--calls-only` for a stripped module) | `ci.yml` after the Linux build; the engine tests |
| `speed_gate.py` | the speed gate: instructions per call under callgrind, base against new build (Adding Operations.md §6) | by hand; `batch-bench.yml` |
| `gen_stub.py` | regenerates the class section of `__init__.pyi` | `tests/engine/test_typing.py`; CLAUDE.md |
| `gen_api_docs.py` | regenerates the function pages from docstrings | `tests/engine/test_api_docs.py`; CLAUDE.md |
| `make_gallery.py` | regenerates the plot images the guides show (needs plotly and kaleido) | by hand |
| `pytest_shards.py` | runs the suites as several pytest processes | `asan.yml`; CLAUDE.md |
| `compile_share.py` | compiles one share of the engine's units, for a build spread over several machines | `ci.yml` (`linux-share`, `windows-share`) |
| `select_tests.py` | the tests a PR's changed paths can affect (the per-PR tier) | `ci.yml` (scope); CLAUDE.md |
| `pc_runner/` | CI's Windows compile and a second run of its tests on the maintainer's PC when it is free: setup, the agent, the hold for timing runs, whose code may run | `ci.yml` (`scope`, `pc-build`, `pc-test`); by hand (its README) |
| `win_sampler.py` | sampling profiler for a Windows Python thread | by hand; CLAUDE.md |
| `build_profile.py` | per-unit compile time and peak memory (a compiler launcher), and their ranking | by hand (`documentation/internals/Build System.md`) |
| `int_sweep.py`, `extreme_sweep.py` | integer and extreme-value sweeps against exact references | by hand |

The API-surface checks are tests (`tests/engine/test_api_surface.py`), not scripts here.
