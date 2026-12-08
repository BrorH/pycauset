"""Run the test suite as several pytest processes at once.

    python tools/pytest_shards.py N [pytest arguments ...]

For the sanitizer job and for a quick local run of the gates (the engine and block-matrix
suites: a minute in one process, half of that in four). pytest-xdist is not used for the
sanitized build: the sanitizers write their report to the process's own stderr and end the
process, which a worker's output capture and restart would hide. Here every process is a
plain `pytest` with its own log, so `-s` and `-x` mean what they mean for one process.

Process i of N runs every N-th test of the collection, starting at the i-th (`--shard i/N`,
tests/conftest.py), so the slow tests and the large files are spread evenly. Tests marked
`timed` (tests/conftest.py: they assert a wall-clock bound, such as an interrupt arriving
within a deadline) are left out and run afterwards in one process with the machine to
themselves: next to three other busy processes they fail. Each log is printed when its process
has ended; the exit status is 1 if any process failed.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv: list[str]) -> int:
    n = int(argv[0])
    args = argv[1:]
    t0 = time.time()
    running = []
    for i in range(n):
        log = tempfile.NamedTemporaryFile("w+", prefix=f"shard{i}_", suffix=".log", delete=False)
        cmd = [sys.executable, "-m", "pytest", *args, "-m", "not timed", "--shard", f"{i}/{n}"]
        running.append((i, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
    failed = False
    for i, proc, log in running:
        status = proc.wait()
        log.seek(0)
        print(f"===== process {i + 1} of {n}: exit status {status}, {time.time() - t0:.0f} s =====", flush=True)
        sys.stdout.write(log.read())
        sys.stdout.flush()
        log.close()
        os.unlink(log.name)
        failed = failed or status != 0
    if not failed:
        print("===== the timed tests, alone =====", flush=True)
        code = subprocess.call([sys.executable, "-m", "pytest", *args, "-m", "timed"], cwd=ROOT)
        failed = code not in (0, 5)  # 5: no timed test in these paths (the atlas has none)
    print(f"===== {'FAILED' if failed else 'passed'}: {n} processes, {time.time() - t0:.0f} s =====", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
