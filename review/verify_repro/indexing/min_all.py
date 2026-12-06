import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np
pc.set_num_threads(2)
def tryit(f):
    try: return f()
    except Exception as e: return "%s: %s" % (type(e).__name__, e)
print("F1 v.T writes ignore the row selection")
for k in [(slice(1, 2), 3), slice(2, None), (np.array([False]), 3)]:
    v = pc.vector(np.arange(6.0)); vt = v.T; a = np.arange(6.0).reshape(1, 6)
    vt[k] = -1; a[k] = -1
    print("  ", k, "pc", np.asarray(vt).tolist(), "np", a.tolist(), "| reads pc", np.asarray(v.T[k]).shape, "np", np.arange(6.0).reshape(1,6)[k].shape)
print("F2 refused vector writes are partial")
v = pc.vector(np.zeros(4, np.int8)); print("  ", tryit(lambda: v.__setitem__(slice(None), [1, 2, 300, 4])), np.asarray(v).tolist())
w = pc.vector(np.zeros(4, np.int32)); print("  ", tryit(lambda: w.__setitem__(slice(None), np.array([1.5, 2, np.inf, 4]))), np.asarray(w).tolist())
M = pc.zeros((1, 4), dtype="int8"); print("   matrix:", tryit(lambda: M.__setitem__((0, slice(None)), [1, 2, 300, 4])), np.asarray(M).tolist())
print("F3 structured classes do not broadcast")
for nm, mk in [("dense", lambda: pc.zeros((4, 4))), ("Triangular", lambda: pc.TriangularMatrix(4, has_diagonal=True)), ("Symmetric", lambda: pc.SymmetricMatrix(4)), ("Diagonal", lambda: pc.DiagonalMatrix(4))]:
    r = []
    for k, val in [((slice(0, 2), slice(None)), np.zeros(4)), ((slice(None), slice(None)), np.zeros((1, 4))), (([0, 1], [3]), 0.0), (([0], [1, 2, 3]), 0.0)]:
        X = mk(); r.append(str(tryit(lambda: X.__setitem__(k, val)) or "ok"))
    print("  ", nm, r)
v = pc.vector(np.zeros(3)); print("   vector v[:] = ones((1,3)):", tryit(lambda: v.__setitem__(slice(None), np.ones((1, 3)))))
print("F4 structured classes / vectors do not cast arrays as astype")
for nm, mk in [("dense", lambda: pc.zeros((4, 4), dtype="uint8")), ("Triangular", lambda: pc.TriangularMatrix(4, dtype="uint8", has_diagonal=True)), ("Symmetric", lambda: pc.SymmetricMatrix(4, dtype="uint8"))]:
    X = mk(); print("  ", nm, tryit(lambda: X.__setitem__((0, slice(None)), np.array([-1, 256, 3, 4]))) or np.asarray(X)[0].tolist())
for nm, mk in [("dense", lambda: pc.zeros((4, 4))), ("Symmetric", lambda: pc.SymmetricMatrix(4))]:
    X = mk(); print("  ", nm, "complex array:", tryit(lambda: X.__setitem__((0, slice(None)), np.array([1 + 1j, 2, 3, 4]))) or np.asarray(X)[0].tolist())
v = pc.vector(np.zeros(4, np.uint8)); print("   vector uint8 <- int64 [-1,256,3,4]:", tryit(lambda: v.__setitem__(slice(None), np.array([-1, 256, 3, 4]))))
a = np.zeros((4, 4), np.uint8); a[0, :] = np.array([-1, 256, 3, 4]); print("   numpy:", a[0].tolist())
print("F5 empty selections on structured classes")
T = pc.TriangularMatrix(3); print("  ", "T[0:0, :] = zeros(3):", tryit(lambda: T.__setitem__((slice(0, 0), slice(None)), np.zeros(3))))
D = pc.zeros((3, 3)); print("   dense:", tryit(lambda: D.__setitem__((slice(0, 0), slice(None)), np.zeros(3))) or "ok")
Ti = pc.TriangularMatrix(3, dtype="int32"); print("   int32 T[[], []] = inf:", tryit(lambda: Ti.__setitem__(([], []), float("inf"))) or "accepted")
Di = pc.zeros((3, 3), dtype="int32"); print("   int32 dense:", tryit(lambda: Di.__setitem__(([], []), float("inf"))) or "accepted")
vi = pc.vector(np.zeros(3, np.int8)); print("   int8 vector v[5:] = 300:", tryit(lambda: vi.__setitem__(slice(5, None), 300)) or "accepted")
print("F6 window / copy of a scaled Hermitian view with inf")
H = pc.HermitianMatrix(2); H[0, 0] = float("inf"); V = 2 * H
print("   numpy", 2 * np.asarray(H)[0, 0], "export", np.asarray(V)[0, 0], "V[0,0]", V[0, 0], "V[0]", V[0].tolist()[0], "V[...]", V[...][0, 0], "V[0:1,0:1]", V[0:1, 0:1][0, 0], "V.copy()", V.copy()[0, 0], type(V.copy()).__name__)
print("F8 signed zeros in principal windows of -T")
T = pc.TriangularMatrix(2, has_diagonal=True); T[:, :] = [[1.0, 1.0], [0.0, 1.0]]; N = -T
print("   export", np.asarray(N)[1, 0], "N[1,0]", N[1, 0], "N[1]", N[1].tolist(), "N[...]", np.asarray(N[...])[1, 0], "N[:, :]", np.asarray(N[:, :])[1, 0], "numpy", (-np.triu(np.ones((2, 2))))[1, 0])
print("F9 M[()]")
M = pc.matrix(np.ones((2, 2))); print("  ", tryit(lambda: M[()]), "| vector:", np.asarray(pc.vector([1.0, 2.0])[()]).tolist())
print("S[:, :] = non-symmetric")
S = pc.SymmetricMatrix(2); S[:, :] = np.array([[1.0, 2.0], [3.0, 4.0]]); print("  ", np.asarray(S).tolist(), tryit(lambda: pc.symmetric(np.array([[1.0, 2.0], [3.0, 4.0]]))))
