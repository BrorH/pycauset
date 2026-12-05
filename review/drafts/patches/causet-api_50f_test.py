

def test_a_float_or_bool_seed_is_refused():
    # seed=1.0 went through random.Random(1.0) and gave another set than seed=1; seed=True was
    # kept as the seed (repr "seed=True").
    for bad in (1.0, True, np.True_, b"ab"):
        with pytest.raises(TypeError, match="seed must be an integer or a string"):
            pc.causet(n=3, seed=bad)
