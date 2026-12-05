from _h import *
# docs: "NumPy's linalg.pinv with its default cutoff ... max(m, n) * eps * max(s)".
# NumPy 2.4's default is rcond = 1e-15 (rtol=None gives max(m, n) * eps). They differ for float32 input.
rng = np.random.default_rng(0)
u = rng.standard_normal((6, 2)).astype(np.float32)
a = (u @ u.T).astype(np.float32)                      # rank 2, float32 round-off in the other singular values
print("singular values:", np.linalg.svd(a, compute_uv=False))
P = np.asarray(pc.pinv(pc.matrix(a)))
print("max|pc.pinv|                       %.4g" % np.abs(P).max())
print("max|np.linalg.pinv(a)|   (default) %.4g" % np.abs(np.linalg.pinv(a)).max())
print("max|np.linalg.pinv(a, rtol=None)|  %.4g" % np.abs(np.linalg.pinv(a, rtol=None)).max())
print("pc == numpy default:", np.allclose(P, np.linalg.pinv(a), rtol=1e-2, atol=1e-3), " pc == numpy rtol=None:", np.allclose(P, np.linalg.pinv(a, rtol=None), rtol=1e-2, atol=1e-3))
print("numpy", np.__version__)
