

def test_links_of_an_order_that_is_not_transitive_raise():
    # links() kept a pair joined by a 2-chain when the matrix was not transitive (validate=False,
    # or writes into c.C): the kernel ORs only the links' futures, which is C & ~(C @ C > 0) for
    # a transitive order only. It now checks transitivity on the way and raises ValueError.
    M = np.zeros((4, 4), bool)
    M[0, 1] = M[0, 2] = M[0, 3] = M[1, 2] = M[2, 3] = True  # 1 -> 2 -> 3 without 1 -> 3
    with pytest.raises(ValueError, match="not transitive"):
        pc.CausalSet(matrix=pc.causal_matrix(M), validate=False).links()
    rng = np.random.default_rng(45)
    for n in (5, 63, 64, 65, 130):
        for _ in range(10):
            a = _closure(np.triu(rng.random((n, n)) < 4.0 / n, 1))
            ai = a.astype(np.int64)
            np.testing.assert_array_equal(to_np(pc.CausalSet(matrix=pc.causal_matrix(a)).links()),
                                          a & ~((ai @ ai) > 0))
            idx = np.argwhere(a)
            if len(idx) == 0:
                continue
            b = a.copy()
            b[tuple(idx[rng.integers(len(idx))])] = False  # one relation dropped: maybe not transitive
            bi = b.astype(np.int64)
            c = pc.CausalSet(matrix=pc.causal_matrix(b), validate=False)
            if (((bi @ bi) > 0) & ~b).any():
                with pytest.raises(ValueError, match="not transitive"):
                    c.links()
            else:
                np.testing.assert_array_equal(to_np(c.links()), b & ~((bi @ bi) > 0))
    c = pc.causet(n=100, seed=3)
    C = to_np(c.C)
    Ci = C.astype(np.int64)
    i, j = np.argwhere(C & ((Ci @ Ci) > 0))[0]  # a relation with an element between
    c.C[int(i), int(j)] = False
    with pytest.raises(ValueError, match="not transitive"):
        c.links()
# Uses the module's existing _closure helper (test_regressions.py line 284). On pkg_current it fails (DID NOT RAISE). With a NumPy simulation of the kernel plus the new check patched in, it passes, including the c.C write. The C++ itself is not built here.