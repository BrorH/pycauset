

def test_a_backing_file_the_disk_cannot_hold_says_so():
    # A backing file the disk cannot hold (a causal set of n = 10**7 needs 6 TB) raised
    # RuntimeError "Failed to set end of file", with no file, size or reason. 800 TB of float64
    # zeros exceeds any disk, so the check does not depend on the machine's free space.
    import sys

    if sys.platform != "win32":
        pytest.skip("Linux and macOS make a sparse file of any size")
    with pytest.raises(RuntimeError, match=r"Could not size the backing file .* bytes \("):
        pc.zeros((10**7, 10**7))
