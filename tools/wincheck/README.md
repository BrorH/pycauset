# Windows checks on GitHub's runners

`.github/workflows/windows-checks.yml` builds one commit of the engine (`new`), and optionally a
second (`old`), on `windows-latest` with MSVC, and runs one command against them. It exists for
the Windows runs a change owes when no Windows PC is at hand: correctness past the memory limit,
freeze scenarios, crash safety, the Windows-only I/O and memory-reading code.

The jobs are the list in `jobs.json`, one object each:

| key | meaning |
|---|---|
| `name` | the job's name and artifact (`wincheck-NAME`) |
| `new` | the commit (full SHA), branch or tag to build: `$NEW` |
| `old` | optional second build: `$OLD` |
| `tests` | `true`: configure with `-DBUILD_TESTS=ON` and build every target (ctest's binaries) |
| `timeout` | job minutes (GitHub's cap is 360) |
| `os` | optional runner image (default `windows-latest`, VS 18; `windows-2022` for VS 2022) |
| `run` | a bash command, run in `$NEW` |

The command sees `$NEW` / `$OLD` (worktrees, each with `python/pycauset/_pycauset.pyd`, and its
commit in `BUILT_FROM`), `$WC` (this branch's checkout, for these scripts), `$WORK` (scratch on the
drive with the most room; `TMP` points into it) and `$OUT` (uploaded as the artifact: `run.log`,
`runner.json`, the benchmark database rows under `db/`).

Run them by pushing a change to `jobs.json` on a branch the workflow lists (`wincheck/**`), or with
`workflow_dispatch` (the Actions tab, or
`gh api repos/BrorH/pycauset/actions/workflows/windows-checks.yml/dispatches -f ref=BRANCH -f inputs[jobs]='[...]'`)
once the workflow is on the default branch.

The scripts: `probe.py` (the runner: RAM, CPU, drives, page file, Defender, a 2 GB write),
`build.sh`, `pm_part.py` (a part of the atlas's past-memory column in P processes), `freeze.py`
(A + A.T / A.T.copy() past the RAM with a writer beside it and a responsiveness sampler),
`kill_save.py` (a save killed at random moments: the file is old or new, never torn),
`mem_reading.py` (the engine's memory reading against the OS's), `io_routes.py` (explicit vs mapped
routes past the limit: same bytes), and `jobs/*.sh` (the jobs' commands).

**Runner numbers are not PC numbers.** The runners' disks are network-backed and shared, and their
speed varies by job: an old vs new ratio from one job, measured in turns, is the most a runner time
supports. Correctness, freezes and crashes count as on any machine.
