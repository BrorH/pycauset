import numpy as np, pycauset as pc
v = pc.vector([1, 2, 3])
for shape in [(1, 3), (2, 3)]:
    M = pc.matrix(np.full(shape, 2))
    for name, f, g in [("v < M", lambda: v < M, lambda: np.asarray(v) < np.asarray(M)),
                       ("M > v", lambda: M > v, lambda: np.asarray(M) > np.asarray(v)),
                       ("v == M", lambda: v == M, lambda: np.asarray(v) == np.asarray(M)),
                       ("v + M", lambda: v + M, lambda: np.asarray(v) + np.asarray(M)),
                       ("v < ndarray", lambda: v < np.full(shape, 2), lambda: np.asarray(v) < np.full(shape, 2))]:
        try:
            r = f(); print("M%s %-12s pc %-12s %-8s numpy %s" % (shape, name, type(r).__name__, tuple(r.shape), g().shape))
        except Exception as e:
            print("M%s %-12s pc raised %s: %s; numpy %s" % (shape, name, type(e).__name__, e, g().shape))
