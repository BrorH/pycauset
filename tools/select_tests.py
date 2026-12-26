"""Which tests a pull request runs: the ones its changed paths can affect (CI's per-PR tier).

Reads the PR's changed paths (one per line, stdin) and prints three lines for CI's `scope`
job (also usable by hand: `git diff --name-only origin/r2... | python tools/select_tests.py`):

    linux=<pytest paths, or "all">     the Linux job's engine suite
    windows=<pytest paths, or "all">   the Windows job's engine suite
    atlas=true|false                   whether the Linux job runs the atlas

The whole suite, on both systems, runs once per batch (batch-bench.yml calls ci.yml every 5
merged PRs, as for the benchmarks), on a push to main and on a PR labelled `full-ci`. A test this
tier leaves out is caught there, within about five merges; the batch's failure issue lists the
PRs merged since the last batch.

The rules, in order, for each changed path:
1. Documentation and the benchmark database: nothing (ci.yml's scope already skips such PRs).
2. A test file: that file.
3. A narrow area (AREAS below: the causal-set and order code, the plots and the builder page,
   the tools, the benchmarks, the workflows): the area's tests. For a tool or a benchmark, the
   tests that name its file's stem (so a new test of a tool is found without editing this file).
4. Anything else (the engine's C++, the bindings, the build, the Python package's core, a
   conftest): the whole engine suite on Linux, with the atlas, and the platform tests on
   Windows (PLATFORM: files, mapping, memory, threads and processes, the behaviour that differs
   between the systems). Unknown paths fall here: the default is broad, never narrow.
Every selection that is not "all" also runs SMOKE (the API's surface and the conformance table).
"""

from __future__ import annotations

import fnmatch
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = "tests/engine"

# Never a reason to run tests (the same list as ci.yml's scope job).
NOTHING = ["documentation/*", "overrides/*", "benchmarks/db/*", "mkdocs.yml", "requirements-docs.txt", "*.md"]

# Always run with a narrowed selection: cheap, and they touch every layer once.
SMOKE = ["test_api_surface.py", "test_conformance.py", "test_invariants.py",
         "test_operator_table.py", "test_operation_routes.py"]  # (a new operation may be Python only)

# The behaviour that differs between Linux and Windows (files, mapping, page protection, the
# heap, threads, fork / spawn): what the Windows job runs for a broad engine change.
PLATFORM = [
    "test_explicit_*.py", "test_file_*.py", "test_io_trace.py", "test_out_of_core.py",
    "test_packed_reads.py", "test_persistence.py", "test_pickle_storage.py", "test_read_*.py",
    "test_round_trips.py", "test_save_*.py", "test_storage.py", "test_strided_file_reads.py",
    "test_unicode_paths.py", "test_written_once.py", "test_fork_writes.py",
    "test_room_conservation.py", "test_memory_pressure.py", "test_scratch_meter.py",
    "test_regress_persistence_process.py", "test_blas_turns.py", "test_gil_audit.py",
    "test_long_runs.py", "test_batch_env.py", "test_entry_plan_result_bytes.py",
]

# Narrow areas: changed path globs -> test file globs (in tests/engine unless they name a folder).
AREAS = [
    (["src/causet/*", "include/pycauset/causet/*", "src/order/*", "include/pycauset/order/*",
      "src/bindings/bind_causet.cpp", "src/bindings/bind_order.cpp",
      "python/pycauset/causet.py", "python/pycauset/spacetime.py", "python/pycauset/synthetic.py"],
     ["test_causet*.py", "test_order_*.py", "test_points_causet.py", "test_space_*.py",
      "test_natural_labelling.py", "test_poset_string.py", "test_regress_causet.py",
      "test_coordinate_edits.py", "test_build.py", "test_sampler.py", "test_closures.py",
      "test_bit_products_exact.py", "test_popcount.py"]),
    (["python/pycauset/vis.py", "python/pycauset/_web/*"],
     ["test_plots*.py", "test_vis_*.py", "test_build.py"]),
]

# Paths whose tests are the ones naming the file's stem (plus SMOKE).
BY_STEM = ["tools/*", "benchmarks/*"]

# Paths that need no engine tests beyond SMOKE (their own run exercises them).
SMOKE_ONLY = [".github/*", ".gitignore", ".gitattributes"]


def _match(path: str, globs: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, g) for g in globs)


def _tests(globs: list[str]) -> set[str]:
    out = set()
    for g in globs:
        base = g if "/" in g else f"{ENGINE}/{g}"
        out.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(base))
    return out


def _naming(stem: str) -> set[str]:
    word = re.compile(rf"\b{re.escape(stem)}\b")
    out = set()
    for p in list((ROOT / "tests").glob("**/test_*.py")):
        try:
            if word.search(p.read_text(encoding="utf-8", errors="ignore")):
                out.add(p.relative_to(ROOT).as_posix())
        except OSError:
            pass
    return out


def select(paths: list[str]) -> dict[str, str]:
    broad = False
    chosen: set[str] = set()
    for path in (p.strip() for p in paths):
        if not path or _match(path, NOTHING):
            continue
        if fnmatch.fnmatch(Path(path).name, "test_*.py") and path.startswith("tests/"):
            if (ROOT / path).exists():
                chosen.add(path)
            continue
        area = next((tests for globs, tests in AREAS if _match(path, globs)), None)
        if area is not None:
            chosen |= _tests(area)
        elif _match(path, BY_STEM):
            chosen |= _naming(Path(path).stem)
        elif _match(path, SMOKE_ONLY):
            pass
        else:
            broad = True
    if broad:
        windows = sorted(_tests(PLATFORM + SMOKE) | chosen)
        return {"linux": "all", "windows": " ".join(windows), "atlas": "true"}
    if not chosen and not any(p.strip() and not _match(p.strip(), NOTHING) for p in paths):
        return {"linux": "", "windows": "", "atlas": "false"}
    tests = " ".join(sorted(chosen | _tests(SMOKE)))
    return {"linux": tests, "windows": tests, "atlas": "false"}


if __name__ == "__main__":
    for k, v in select(sys.stdin.read().splitlines()).items():
        print(f"{k}={v}")
