"""Index results of a causal matrix (math/Gather.hpp index_positions): pc.nonzero(C) against
NumPy's np.nonzero of the unpacked bool array, where that fits in memory; pc.argwhere; the count
pass alone (`pc._native._index_positions(C, "count")`, the first of the tool's two passes) where
the results would not fit (n = 10^5 at ~25% density: 2.5e9 pairs, 40 GB). With --mask, a[mask] of a
dense matrix (math/Gather.hpp gather_dense_masked) against NumPy's: B[M] with the mask made once, and
B[B > 0] with its comparison, for float64, float32 and int32 (about half the positions set).

    python benchmarks/index_results.py --n 20000 50000 --count-only 100000
    python benchmarks/index_results.py --n --mask 200 1000 2000 4000 --repeat 9
"""
from __future__ import annotations

import argparse
import gc
import time

import pycauset as pc

import numpy as np  # noqa: E402 (after pycauset)
from benchdb import Run, add_arguments


def _time(fn, repeat: int) -> tuple[list[float], object]:
    out, r = [], None
    for _ in range(repeat):
        r = None
        gc.collect()
        t0 = time.perf_counter()
        r = fn()
        out.append(time.perf_counter() - t0)
    return out, r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, nargs="*", default=[20000], help="full nonzero / argwhere at these sizes")
    ap.add_argument("--numpy-max", type=int, default=20000, help="largest n also timed in NumPy")
    ap.add_argument("--count-only", type=int, nargs="*", default=[], help="the count pass alone at these sizes")
    ap.add_argument("--mask", type=int, nargs="*", default=[], help="a[mask] of dense matrices at these sizes")
    ap.add_argument("--repeat", type=int, default=3)
    add_arguments(ap)
    args = ap.parse_args()
    rec = Run("index_results", args, settings={"threads": pc.get_num_threads()})
    for n in args.n + args.count_only:
        C = pc.causet(n, seed=1).C
        pairs = pc._native._index_positions(C, "count")
        params = {"n": n, "pairs": pairs}
        t, _ = _time(lambda C=C: pc._native._index_positions(C, "count"), args.repeat)
        rec.add("count", t, group="causal", params=params, impl="pycauset")
        print(f"n={n} pairs={pairs:.3e} count {min(t):.3f}s")
        if n in args.count_only:
            continue
        t, r = _time(lambda C=C: pc.nonzero(C), args.repeat)
        rec.add("nonzero", t, group="causal", params=params, impl="pycauset")
        print(f"n={n} pc.nonzero {min(t):.3f}s ({16 * pairs / min(t) / 1e9:.2f} GB/s of results)")
        del r
        t, r = _time(lambda C=C: pc.argwhere(C), args.repeat)
        rec.add("argwhere", t, group="causal", params=params, impl="pycauset")
        print(f"n={n} pc.argwhere {min(t):.3f}s")
        del r
        if n <= args.numpy_max:
            a = np.asarray(pc.to_numpy(C, allow_huge=True))
            t, r = _time(lambda: np.nonzero(a), args.repeat)
            rec.add("nonzero", t, group="causal", params=params, impl="numpy")
            print(f"n={n} np.nonzero {min(t):.3f}s (of the unpacked bool array)")
            del r, a
        del C
        gc.collect()
    for n in args.mask:
        rng = np.random.default_rng(0)
        for dt in ("float64", "float32", "int32"):
            a = rng.integers(-5, 5, (n, n)).astype(dt) if dt == "int32" else rng.standard_normal((n, n)).astype(dt)
            B, m = pc.matrix(a), a > 0
            M = B > 0
            assert np.array_equal(np.asarray(B[M]), a[m])
            params = {"n": n, "dtype": dt, "selected": int(m.sum())}
            cases = (("B[M]", lambda B=B, M=M: B[M], lambda: a[m]),
                     ("B[B > 0]", lambda B=B: B[B > 0], lambda: a[a > 0]))
            for name, fp, fn in cases:
                fp(), fn()  # (warm)
                tp, _ = _time(fp, args.repeat)
                tn, _ = _time(fn, args.repeat)
                rec.add(name, tp, group="mask", params=params, impl="pycauset")
                rec.add(name, tn, group="mask", params=params, impl="numpy")
                print(f"n={n} {dt} {name}: {1e3 * min(tp):.3f} ms, NumPy {1e3 * min(tn):.3f} ms "
                      f"({min(tp) / min(tn):.2f}x)")
            del B, M, cases
    path = rec.save()
    if path:
        print(f"recorded: {path}")


if __name__ == "__main__":
    main()
