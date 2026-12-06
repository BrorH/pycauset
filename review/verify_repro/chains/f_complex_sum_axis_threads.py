import numpy as np, pycauset as pc
# docs (pycauset.sum): "Float sums are deterministic: the same for any thread count."
rng = np.random.default_rng(0)
for shape in [(8, 8), (16, 16), (32, 32), (64, 64), (68, 81)]:
    a = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    M = pc.matrix(a)
    out = {}
    for th in [1, 2, 3, 4]:
        pc.set_num_threads(th)
        out[th] = np.asarray(M.sum(axis=0))
    same = all(out[t].tobytes() == out[1].tobytes() for t in out)
    print(shape, "complex128 sum(axis=0) identical for 1-4 threads:", same,
          "" if same else "max diff %.3g" % max(np.abs(out[t] - out[1]).max() for t in out))
    pc.set_num_threads(1); r1 = np.asarray(pc.matrix(a.real).sum(axis=0)); pc.set_num_threads(3); r3 = np.asarray(pc.matrix(a.real).sum(axis=0))
    print("      float64 sum(axis=0) identical:", r1.tobytes() == r3.tobytes())
