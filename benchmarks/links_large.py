"""Links of large sprinkles: `CausalSet.links()` at sizes where NumPy's `C & (C @ C == 0)` is out of
reach (causal.py's `links` row times it, so it stops near n = 10^4). PyCauset only.

    python benchmarks/links_large.py                    # 4D, n = 50,000 and 100,000
    python benchmarks/links_large.py --n 200000 --d 4 --routes auto bits

Each row is one sprinkle into the d-dimensional Minkowski diamond (seed 1234) and one `links()`
call, best of `--repeat`, with the derived-value cache off (every call computes). `extra_info`
keeps the number of links and the process's peak resident memory after the row (it only grows: run
one size per process to read it as that row's peak).
"""

from __future__ import annotations

import argparse
import resource

import pycauset as pc

from benchdb import Run, add_arguments

pc._native._set_derived_cache(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[50000, 100000])
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--routes", nargs="+", default=["auto"], choices=["auto", "points", "points-rows", "bits"])
    add_arguments(ap)
    a = ap.parse_args()
    rec = Run("links_large", a, settings={"d": a.d, "repeat": a.repeat, "routes": a.routes})
    print(f"{'route':<12} {'d':>2} {'n':>8} {'seconds':>9} {'links':>12} {'peak RSS GB':>12}")
    for route in a.routes:
        previous = pc.set_order_route(route)
        try:
            for n in a.n:
                cs = pc.spacetime.MinkowskiDiamond(a.d).sprinkle(n, seed=1234)
                out = {}
                t = min(rec.time(lambda: out.__setitem__("L", cs.links()), a.repeat, "links", group="links",
                                 params={"n": n, "d": a.d, "route": route}))
                L = out["L"]
                links = int(pc.sum(L)) if n else 0
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # KiB on Linux
                rec.benchmarks[-1]["extra_info"].update(links=links, peak_rss_gb=round(peak, 3))
                print(f"{route:<12} {a.d:>2} {n:>8} {t:>9.3f} {links:>12} {peak:>12.2f}", flush=True)
        finally:
            pc.set_order_route(previous)
    rec.save()


if __name__ == "__main__":
    main()
