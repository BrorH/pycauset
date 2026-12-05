

def test_set_num_threads_takes_a_count_of_threads():
    # set_num_threads(0) set 1 silently, -2 printed the binding's "incompatible function
    # arguments", 2.0 likewise, and 2**40 was accepted (every loop then ran on one thread, and
    # OpenBLAS's int count wrapped).
    before = pc.get_num_threads()
    try:
        for bad in (0, -2, 2**40):
            with pytest.raises(ValueError, match="between 1 and"):
                pc.set_num_threads(bad)
        for bad in (2.0, "4", True):
            with pytest.raises(TypeError, match="integer"):
                pc.set_num_threads(bad)
        assert pc.get_num_threads() == before
        import os

        with pytest.warns(pc.PyCausetPerformanceWarning, match="hardware threads"):
            pc.set_num_threads((os.cpu_count() or 1) + 1)
        pc.set_num_threads(np.int64(1))
        assert pc.get_num_threads() == 1
    finally:
        pc.set_num_threads(before)
