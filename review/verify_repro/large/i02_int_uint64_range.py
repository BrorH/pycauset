# Value Bounds page: "Past 64 bits the result is computed exactly in int64 or uint64, and an element
# that does not fit raises OverflowError"; "uint64 combined with a signed integer is computed exactly".
# Cases whose every element fits uint64 (or int64) but which raise.
import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np
def t(label, f, exact):
    try:
        r = f(); g = [int(x) for x in np.ravel(np.asarray(r))] if not isinstance(r, int) else [r]
        print("%-46s -> %s %s" % (label, getattr(r, "dtype", type(r).__name__), "OK" if g == exact else "WRONG %s" % g))
    except Exception as e: print("%-46s RAISED %s: %s   (exact %s)" % (label, type(e).__name__, str(e)[:70], exact))
B = pc.matrix(np.array([[5, 7]], dtype=np.int64))
t("int64 [5,7] + 2**63", lambda: B + 2**63, [2**63 + 5, 2**63 + 7])
t("int64 [5,7] * 2**61", lambda: B * 2**61, [5 * 2**61, 7 * 2**61])
t("int8 [5,7] + 2**63", lambda: pc.matrix(np.array([[5, 7]], np.int8)) + 2**63, [2**63 + 5, 2**63 + 7])
A = pc.matrix(np.array([[-5, 7]], dtype=np.int64))
t("int64 [-5,7] + 2**63", lambda: A + 2**63, [2**63 - 5, 2**63 + 7])
t("2**63 - int64 [-5,7]", lambda: 2**63 - A, [2**63 + 5, 2**63 - 7])
u = pc.vector(np.array([2**63 + 5, 3], dtype=np.uint64))
e = pc.vector(np.array([1, 0], dtype=np.int8))
t("u + e (uint64 + int8)", lambda: u + e, [2**63 + 6, 3])
t("pc.dot(u, e) (uint64 . int8)", lambda: pc.dot(u, e), [2**63 + 5])
M = pc.matrix(np.array([[2**63 + 5, 3]], dtype=np.uint64))
t("M @ int8 vector", lambda: M @ e, [2**63 + 5])
t("M @ int8 2x2 identity matrix", lambda: M @ pc.matrix(np.eye(2, dtype=np.int8)), [2**63 + 5, 3])
# int64 vectors whose dot product is in [2**63, 2**64): fits uint64, not int64
n = 9_403_995
x = np.full(n, 990_400, np.int64)
ex_ = n * 990_400 ** 2
print("exact dot = %d (2**63 = %d, 2**64 = %d)" % (ex_, 2**63, 2**64))
t("dot of int64 vectors, sum in (2**63, 2**64)", lambda: pc.dot(pc.vector(x), pc.vector(x)), [ex_])
t("sum of int64 vector, sum in (2**63, 2**64)", lambda: pc.vector(x * 990_400).sum(), [ex_])
X = pc.matrix(x.reshape(1, n)); 
t("(1 x n) @ (n,) int64, in (2**63, 2**64)", lambda: X @ pc.vector(x), [ex_])
