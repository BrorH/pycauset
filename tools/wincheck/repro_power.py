"""Complex power against NumPy (the past-memory column on Windows: power / rpow / pow_float of
complex_float64 wrong in RAM too, right on Linux), and bool << uint.

    python repro_power.py TREE
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.abspath(sys.argv[1]), "python"))
import pycauset as pc  # noqa: E402

import numpy as np  # noqa: E402

rng = np.random.default_rng(1)
a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
b = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
cases = {
    "power(a, b) complex128": (lambda: pc.power(pc.matrix(a), pc.matrix(b)), lambda: np.power(a, b)),
    "power(a, 2.5)": (lambda: pc.power(pc.matrix(a), 2.5), lambda: np.power(a, 2.5)),
    "power(a, 3) int": (lambda: pc.power(pc.matrix(a), 3), lambda: np.power(a, 3)),
    "a ** b": (lambda: pc.matrix(a) ** pc.matrix(b), lambda: a**b),
    "2.0 ** a (rpow)": (lambda: 2.0 ** pc.matrix(a), lambda: 2.0**a),
    "power(a, 0)": (lambda: pc.power(pc.matrix(a), 0), lambda: np.power(a, 0)),
    "power(0j, b)": (
        lambda: pc.power(pc.matrix(np.zeros((4, 4), complex)), pc.matrix(b)),
        lambda: np.power(np.zeros((4, 4), complex), b),
    ),
}
bad = 0
for name, (p, q) in cases.items():
    try:
        got, want = np.asarray(p()), q()
        err = np.nanmax(np.abs(got - want) / np.maximum(1e-300, np.abs(want)))
        same_nan = np.array_equal(np.isnan(got), np.isnan(want))
        ok = err < 1e-12 and same_nan
        bad += not ok
        print(f"{'ok   ' if ok else 'WRONG'} {name}: max rel err {err:.3g}; got[0,0] {got[0, 0]!r} want {want[0, 0]!r}")
    except Exception as e:  # noqa: BLE001
        print(f"RAISE {name}: {type(e).__name__}: {e}")
        bad += 1
x = np.array([[True, False], [True, True]])
for dt in (np.uint8, np.uint16, np.uint32):
    s = np.array([[1, 2], [7, 3]], dtype=dt)
    try:
        got, want = np.asarray(pc.left_shift(pc.matrix(x), pc.matrix(s))), np.left_shift(x, s)
        ok = np.array_equal(got, want) and got.dtype == want.dtype
        bad += not ok
        print(
            f"{'ok   ' if ok else 'WRONG'} left_shift(bool, {np.dtype(dt).name}):"
            f" got {got.tolist()} {got.dtype} want {want.tolist()} {want.dtype}"
        )
    except Exception as e:  # noqa: BLE001
        print(f"RAISE left_shift bool x {np.dtype(dt).name}: {type(e).__name__}: {e}")
print(f"{bad} wrong")
sys.exit(1 if bad else 0)
