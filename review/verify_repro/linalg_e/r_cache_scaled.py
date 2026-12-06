import pycauset as pc, numpy as np, warnings
warnings.simplefilter("ignore")
for dt in ("float16", "float32", "complex_float16"):
    d = np.array([3.371, 1.13]).astype(np.float16 if dt == "float16" else (np.float32 if dt == "float32" else np.complex64))
    for first in (False, True):
        D = pc.diag(pc.vector(d, dtype=dt))
        if first:
            pc.eigvals(D); pc.inv(D); pc.det(D)          # compute (and cache) on the unscaled matrix
        S = 2.5 * D
        vals = np.asarray(S).diagonal()
        print("%-16s eigvals(D) first=%-5s  values of 2.5*D %s  eigvals %s  det %r  inv[0,0] %r (1/value %r)" % (
            dt, first, vals.tolist(), np.asarray(pc.eigvals(S)).tolist(), pc.det(S), np.asarray(pc.inv(S))[0, 0].item(), (1 / vals[0].astype(np.complex128)).item()))
