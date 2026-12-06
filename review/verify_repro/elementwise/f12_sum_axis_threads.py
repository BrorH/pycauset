import pycauset as pc, numpy as np
for dt, n in (("float64", 700), ("float32", 1000)):
    rng = np.random.default_rng(0)
    a = (rng.standard_normal((n, n)) * 10.0 ** rng.integers(-3, 3, size=(n, n))).astype(dt)
    M = pc.matrix(a)
    res = {}
    for t in (1, 2, 4):
        pc.set_num_threads(t)
        res[t] = [np.asarray(M.sum(axis=0)).copy(), np.asarray(M.sum(axis=1)).copy(), np.asarray(M.mean(axis=0)).copy()]
    for t in (2, 4):
        print(dt, n, "threads %d vs 1: elements differing in sum(axis=0) %d, sum(axis=1) %d, mean(axis=0) %d" % (
            t, (res[t][0] != res[1][0]).sum(), (res[t][1] != res[1][1]).sum(), (res[t][2] != res[1][2]).sum()))
