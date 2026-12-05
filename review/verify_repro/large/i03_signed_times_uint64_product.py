# Products of a signed-integer operand with a uint64 operand raise ValueError even when every value
# is small, while element-wise + - * of the same operands work (Value Bounds page: "uint64 combined
# with a signed integer is computed exactly in int64 or uint64").
import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np
n = 300
rng = np.random.default_rng(0)
a8 = rng.integers(-3, 4, (n, n)).astype(np.int8)
u = rng.integers(0, 5, n).astype(np.uint64)
U = rng.integers(0, 5, (n, n)).astype(np.uint64)
ref_v = a8.astype(np.int64) @ u.astype(np.int64)
for lab, f, ref in (
        ("dense int8 @ uint64 vector", lambda: pc.matrix(a8) @ pc.vector(u), ref_v),
        ("diag int8 @ uint64 vector", lambda: pc.diag(pc.vector(np.diag(a8).copy())) @ pc.vector(u), np.diag(a8).astype(np.int64) * u.astype(np.int64)),
        ("dense int8 @ uint64 matrix", lambda: pc.matrix(a8) @ pc.matrix(U), a8.astype(np.int64) @ U.astype(np.int64)),
        ("uint64 vector @ int8 matrix", lambda: pc.vector(u) @ pc.matrix(a8), u.astype(np.int64) @ a8.astype(np.int64)),
        ("dot(int8 vector, uint64 vector)", lambda: pc.dot(pc.vector(a8[0]), pc.vector(u)), int(a8[0].astype(np.int64) @ u.astype(np.int64))),
        ("dense int8 + uint64 matrix (works)", lambda: pc.matrix(a8) + pc.matrix(U), a8.astype(np.int64) + U.astype(np.int64)),
        ("dense int8 * uint64 matrix (works)", lambda: pc.matrix(a8) * pc.matrix(U), a8.astype(np.int64) * U.astype(np.int64))):
    try:
        r = f(); g = np.asarray(r) if not np.isscalar(r) else np.asarray(r)
        print("%-36s -> %s %s" % (lab, getattr(r, "dtype", type(r).__name__), "OK" if np.array_equal(g.astype(np.int64), ref) else "WRONG"))
    except Exception as e:
        print("%-36s RAISED %s: %s" % (lab, type(e).__name__, str(e)[:80]))
print("NumPy: int8 @ uint64 ->", (a8 @ u).dtype)
