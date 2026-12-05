

def test_a_causal_set_is_not_exported_as_a_pickled_object(tmp_path):
    # pc.to_numpy(c), pc.save_npy(c, path), pc.save_npz and convert_file of a causal-set file to
    # .npy gave (or wrote) NumPy's 0-d object array, the pickled CausalSet, which np.load
    # refuses. They raise; np.asarray(c) stays NumPy's object array, as for any Python object,
    # so causal sets still fit in object arrays.
    c = pc.causet(n=20, seed=1)
    exports = (pc.to_numpy, lambda x: pc.save_npy(x, tmp_path / "c.npy"),
               lambda x: pc.save_npz(x, tmp_path / "c.npz"))
    for export in exports:
        with pytest.raises(TypeError, match=r"c\.C"):
            export(c)
    p = tmp_path / "c.pycauset"
    c.save(p)
    with pytest.raises(TypeError, match="holds a CausalSet"):
        pc.convert_file(p, tmp_path / "c2.npy")
    assert not any((tmp_path / f).exists() for f in ("c.npy", "c.npz", "c2.npy"))
    pc.convert_file(p, tmp_path / "c3.pycauset")  # .pycauset to .pycauset still copies it
    assert isinstance(pc.load(tmp_path / "c3.pycauset"), pc.CausalSet)
    ensemble = np.array([c, pc.causet(n=5, seed=2)], dtype=object)
    assert ensemble.shape == (2,) and ensemble[0] is c
    pc.save_npy(c.C, tmp_path / "C.npy")
    np.testing.assert_array_equal(np.load(tmp_path / "C.npy"), to_np(c.C))
# Checked: on pkg_current it fails (to_numpy(c): DID NOT RAISE TypeError); on a package copy with p45c+p46c+p47c (Python files) it passes.