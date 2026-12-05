

def test_numpy_integer_seeds_are_integers():
    # seed=np.int64(4) raised random.Random's "The only supported seed types are ...".
    a, b = pc.causet(n=30, seed=np.int64(4)), pc.causet(n=30, seed=4)
    assert a.seed == 4 and np.array_equal(to_np(a.C), to_np(b.C))
