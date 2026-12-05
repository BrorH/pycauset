

@pytest.mark.timed
def test_a_high_dimensional_diamond_sprinkles_at_once_and_uniformly():
    # MinkowskiDiamond(d) drew its points by rejection from the bounding box, which accepts a
    # fraction 2 V_{d-1} / (d 2^d) of the draws (2e-6 in d = 15, 4e-9 in d = 20): 500 points took
    # 18 s in d = 15 and hours in d = 20. Points are now drawn directly, uniform in any dimension.
    import time

    start = time.perf_counter()
    pc.causet(n=500, spacetime=pc.spacetime.MinkowskiDiamond(15), seed=1)
    assert time.perf_counter() - start < 1.0
    for d in (2, 4, 20, 40):
        c = pc.causet(n=2000, spacetime=pc.spacetime.MinkowskiDiamond(d), seed=1)
        x = c.coordinates()
        h = np.minimum(x[:, 0], 1 - x[:, 0])
        r = np.linalg.norm(x[:, 1:], axis=1)
        assert np.all(r < h)
        # Uniform in the diamond: (2h)^d (which time slice) and (r / h)^(d - 1) (where in the
        # slice's ball) are uniform on [0, 1].
        for u in ((2 * h) ** d, (r / h) ** (d - 1)):
            assert abs(u.mean() - 0.5) < 0.03 and abs((u < 0.25).mean() - 0.25) < 0.04
