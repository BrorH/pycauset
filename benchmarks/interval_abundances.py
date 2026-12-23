"""interval_abundances(kmax) of a sprinkled diamond: the time a bound takes (catalog 640).

    python benchmarks/interval_abundances.py --n 150000 --d 2 --kmax 0 2 8 [--build new]

Each measurement on a fresh set (the counts are a derived value, kept once computed). The link
count (`links().sum()`) is timed beside them for scale. `--build` names the tree in the profile
(an old-vs-new pair from one session).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchdb  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=150_000)
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--kmax", type=int, nargs="+", default=[0, 2, 8])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--build", default="new")
    benchdb.add_arguments(ap)
    a = ap.parse_args(argv)
    import pycauset as pc

    run = benchdb.Run("interval_abundances", a, settings={"build": a.build})
    st = pc.spacetime.MinkowskiDiamond(a.d)
    params = {"n": a.n, "d": a.d}
    c = st.sprinkle(a.n, seed=a.seed)
    t = time.perf_counter()
    links = int(pc.sum(c.links()))
    run.add("links().sum()", time.perf_counter() - t, group="intervals", params=params, links=links)
    print(f"links().sum() {links} {time.perf_counter() - t:.2f} s", flush=True)
    for k in a.kmax:
        c = st.sprinkle(a.n, seed=a.seed)
        c.C[0, 0]  # the bits built outside the timing
        t = time.perf_counter()
        ab = c.interval_abundances(k)
        el = time.perf_counter() - t
        run.add(f"interval_abundances(kmax={k})", el, group="intervals", params=params, total=int(ab.sum()))
        print(f"kmax={k} {el:.2f} s sum {int(ab.sum())}", flush=True)
    run.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
