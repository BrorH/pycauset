"""Targeted: element / slice writes into structured classes and their views, checked against the documented mirror rules."""
import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np, sys, collections
fails = collections.OrderedDict()
def F(sig, detail, seed):
    if sig not in fails: fails[sig] = 1; print("FAIL", sig, "| seed", seed, "|", detail[:500], flush=True)
    else: fails[sig] += 1
def mirror(cls, v):
    return {"sym": v, "asym": -v, "herm": np.conj(v), "skew": -np.conj(v)}[cls]
start, end = int(sys.argv[1]), int(sys.argv[2])
for seed in range(start, end):
    rng = np.random.default_rng(seed)
    cls = str(rng.choice(["sym", "asym", "herm", "skew", "tri", "trid", "diag"]))
    n = int(rng.choice([1, 2, 3, 4, 5, 9]))
    if cls in ("herm", "skew"): dt = str(rng.choice(["complex_float64", "complex_float32", "complex_float16"]))
    elif cls == "asym": dt = str(rng.choice(["int8", "int32", "int64", "float32", "float64", "complex_float64", "float16"]))
    else: dt = str(rng.choice(["int8", "uint8", "int32", "uint64", "float32", "float64", "complex_float64", "bool", "float16"]))
    cx = dt.startswith("complex"); isint = dt.startswith(("int", "uint")); isb = dt == "bool"
    def val():
        if isb: return bool(rng.integers(0, 2))
        if isint: return int(rng.integers(0 if dt.startswith("u") else -5, 6))
        v = float(rng.integers(-8, 9)) / 2
        return complex(v, float(rng.integers(-8, 9)) / 2) if cx else v
    C = {"sym": pc.SymmetricMatrix, "asym": pc.AntiSymmetricMatrix, "herm": pc.HermitianMatrix, "skew": pc.SkewHermitianMatrix, "tri": pc.TriangularMatrix, "trid": pc.TriangularMatrix, "diag": pc.DiagonalMatrix}[cls]
    try:
        p = C(n, dtype=dt, has_diagonal=True) if cls == "trid" else C(n, dtype=dt)
        ref = np.zeros((n, n), dtype=np.complex128)
        view = "plain"
        for step in range(int(rng.integers(2, 9))):
            if step and rng.random() < 0.25 and not isb:
                vw = str(rng.choice(["T", "conj", "H", "scale", "neg", "copy", "win"]))
                try:
                    if vw == "T": p = p.T; ref = ref.T.copy()
                    elif vw == "conj": p = p.conj(); ref = ref.conj()
                    elif vw == "H": p = p.H; ref = ref.conj().T.copy()
                    elif vw == "scale":
                        if isint and dt.startswith("u"): continue
                        p = 2 * p; ref = 2 * ref
                    elif vw == "neg":
                        if dt.startswith("u"): continue
                        p = -p; ref = -ref
                    elif vw == "copy": p = p.copy(); ref = ref.copy()
                    elif vw == "win" and ref.shape[0] > 1: p = p[1:, 1:]; ref = ref[1:, 1:].copy()
                    view = vw
                except Exception as e:
                    F("view_exc|%s|%s|%s" % (cls, vw, type(e).__name__), "%s %r" % (dt, e), seed); break
                got = np.asarray(p).astype(np.complex128)
                if got.shape != ref.shape or not np.array_equal(got, ref):
                    F("view_value|%s|%s" % (cls, vw), "dt=%s\nref=%r\ngot=%r" % (dt, ref, got), seed); break
                continue
            k = ref.shape[0]
            if k == 0: break
            i, j = int(rng.integers(0, k)), int(rng.integers(0, k)); v = val()
            tname = type(p).__name__
            before = np.asarray(p).astype(np.complex128)
            if not np.array_equal(before, ref):
                F("pre_value|%s|after_%s" % (cls, view), "dt=%s\nref=%r\ngot=%r" % (dt, ref, before), seed); break
            try:
                if rng.random() < 0.5: p[i, j] = v
                else: p.set(i, j, v)
                ok = True
            except (ValueError, OverflowError, TypeError) as e:
                ok = False; err = e
            got = np.asarray(p).astype(np.complex128)
            if not ok:
                if not np.array_equal(got, ref): F("failed_write_changed|%s|%s" % (tname, view), "dt=%s write (%d,%d)=%r raised %r\nbefore=%r\nafter=%r" % (dt, i, j, v, err, ref, got), seed); break
                continue
            # the write succeeded: the element must read back, the class invariant must hold, nothing else may change
            exp = ref.copy(); exp[i, j] = v
            if tname == "SymmetricMatrix": exp[j, i] = v
            elif tname == "AntiSymmetricMatrix": exp[j, i] = -v
            elif tname == "HermitianMatrix": exp[j, i] = np.conj(v)
            elif tname == "SkewHermitianMatrix": exp[j, i] = -np.conj(v)
            if not np.array_equal(got, exp):
                bad = np.argwhere(got != exp)
                F("write_value|%s|%s" % (tname, view), "dt=%s write (%d,%d)=%r; first wrong element %s: got %r expected %r (before the write %r)" % (dt, i, j, v, tuple(bad[0]), got[tuple(bad[0])], exp[tuple(bad[0])], ref[tuple(bad[0])]), seed); break
            ref = exp; view = "written"
    except Exception as e:
        import traceback; F("harness|%s|%s" % (cls, type(e).__name__), traceback.format_exc()[-500:], seed)
print("done; distinct failures:", len(fails), dict(fails))
