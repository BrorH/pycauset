"""In-RAM `add`, `multiply` and `load+sum` against NumPy at several sizes, for one build.

The build measured is the pycauset on PYTHONPATH (its commit is recorded as `measured_commit`), so
an old build and a new one are compared with the same harness:

    PYTHONPATH=<old tree>/python python benchmarks/inram_parity.py --profile inram-old
    PYTHONPATH=python python benchmarks/inram_parity.py --profile inram-new
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pycauset as pc  # noqa: E402

pc._native._set_derived_cache(False)  # time the computation, not the derived-value cache

import numpy as np  # noqa: E402
from benchdb import Run, add_arguments  # noqa: E402


def _materialize(x):
    return pc.materialize(x) if getattr(x, "is_lazy", False) else x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_arguments(ap)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 4096, 8000])
    ap.add_argument("--repeats", type=int, default=9)
    args = ap.parse_args()
    pydir = Path(pc.__file__).resolve().parents[1]
    rev = subprocess.run(["git", "-C", str(pydir), "rev-parse", "--short=8", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
    rec = Run("inram_parity", args, settings={"measured_python": str(pydir), "measured_commit": rev,
                                               "dtype": "float64"})
    tmp = Path(tempfile.mkdtemp(prefix="inram-"))
    print("build", rev)
    for n in args.sizes:
        rng = np.random.default_rng(0)
        a_np, b_np = rng.standard_normal((n, n)), rng.standard_normal((n, n))
        a, b = pc.matrix(a_np), pc.matrix(b_np)
        np_file, pc_file = tmp / f"a{n}.npy", tmp / f"a{n}.pycauset"
        np.save(np_file, a_np)
        pc.save(a, pc_file)
        cases = [
            ("add", lambda: a_np + b_np, lambda: _materialize(a + b)),
            ("multiply", lambda: a_np * b_np, lambda: _materialize(a * b)),
            ("load+sum", lambda: np.load(np_file).sum(), lambda: pc.sum(pc.load(pc_file))),
        ]
        repeats = args.repeats if n <= 4096 else max(3, min(args.repeats, 5))
        for name, f_np, f_pc in cases:
            t_np = min(rec.time(f_np, repeats, name, group="inram", params={"impl": "numpy", "n": n}))
            t_pc = min(rec.time(f_pc, repeats, name, group="inram", params={"impl": "pycauset", "n": n}))
            print(f"n={n:5d} {name:9s} numpy {t_np * 1e3:8.2f} ms  pycauset {t_pc * 1e3:8.2f} ms  "
                  f"ratio {t_np / t_pc:5.2f}")
    rec.save()


if __name__ == "__main__":
    main()
