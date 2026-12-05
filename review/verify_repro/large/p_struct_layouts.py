import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np
rng = np.random.default_rng(3)
bad = 0
for n in (257, 1023, 1537, 2049):
    for dt in (np.float64, np.float32, np.int16, np.int64, np.complex128, np.uint8, np.bool_):
        base = rng.integers(-3, 4, (2 * n + 3, 2 * n + 3))
        if dt == np.complex128: base = base + 1j * rng.integers(-3, 4, base.shape)
        base = base.astype(dt) if dt != np.bool_ else (base > 0)
        for lay in ("C", "F", "step2", "neg", "Tview"):
            if lay == "C": x = np.ascontiguousarray(base[:n, :n])
            elif lay == "F": x = np.asfortranarray(base[:n, :n])
            elif lay == "step2": x = base[1::2, ::2][:n, :n]
            elif lay == "neg": x = base[::-1, ::-1][:n, :n]
            else: x = base[:n, :n].T
            for t in (1, 9, 20):
                pc.set_num_threads(t)
                cases = []
                if dt != np.bool_:
                    s = np.triu(x) + np.triu(x, 1).T
                    sv = s if lay == "C" else (np.asfortranarray(s) if lay == "F" else s[::-1, ::-1][::-1, ::-1])
                    cases.append(("symmetric", lambda: pc.symmetric(sv), s))
                    if dt not in (np.uint8,):
                        u = np.triu(x, 1); asv = u - u.T
                        cases.append(("antisymmetric", lambda: pc.antisymmetric(asv if lay == "C" else asv.T.T[::1, ::1]), asv))
                    cases.append(("matrix", lambda: pc.matrix(x), x))
                    cases.append(("asarray", lambda: pc.asarray(x), x))
                    cases.append(("vector(row)", lambda: pc.vector(x[n // 2]), x[n // 2]))
                    cases.append(("vector(col)", lambda: pc.vector(x[:, n // 2]), x[:, n // 2]))
                    cases.append(("diag(np)", lambda: pc.diag(np.diagonal(x).copy()) if True else None, np.diag(np.diagonal(x))))
                else:
                    cu = np.triu(x, 1)
                    cases.append(("causal_matrix", lambda: pc.causal_matrix(cu if lay == "C" else np.asfortranarray(cu)), cu))
                    cases.append(("matrix(bool)", lambda: pc.matrix(x), x))
                    cases.append(("vector(bool col)", lambda: pc.vector(x[:, 3]), x[:, 3]))
                for nm, f, ref in cases:
                    try:
                        g = np.asarray(f())
                        if not np.array_equal(g, ref):
                            bad += 1; d = np.argwhere(g != ref); print("WRONG", nm, n, np.dtype(dt).name, lay, t, "count", len(d), "first", d[0].tolist(), flush=True)
                    except Exception as e:
                        bad += 1; print("RAISED", nm, n, np.dtype(dt).name, lay, t, type(e).__name__, str(e)[:80], flush=True)
print("done bad", bad)
