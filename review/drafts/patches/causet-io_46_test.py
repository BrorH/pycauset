

def test_load_checks_the_payload_against_its_checksum(tmp_path):
    # One flipped bit of a .pycauset payload loaded without error as another matrix (a causal
    # set: another, usually not transitive, order); only the header and metadata had CRCs.
    # save writes a checksum of the payload, load checks it; verify=False opens it unchecked.
    from pycauset._internal import persistence

    c = pc.causet(n=200, seed=4)
    p = tmp_path / "c.pycauset"
    c.save(p)
    ref = to_np(c.C)
    offset = persistence._read_active_slot_and_typed_metadata(p)[0]["payload_offset"]
    raw = bytearray(p.read_bytes())
    raw[offset + 5] ^= 0x10  # row 0's sixth byte: one relation of element 0
    p.write_bytes(bytes(raw))
    for load in (pc.load, pc.CausalSet.load):
        with pytest.raises(ValueError, match="does not match its checksum"):
            load(p)
    with pytest.raises(ValueError, match="does not match its checksum"):
        pc.convert_file(p, tmp_path / "c2.pycauset")
    bad = pc.CausalSet.load(p, verify=False)
    assert (to_np(bad.C) != ref).sum() == 1
    for obj in (pc.matrix(np.arange(12.0).reshape(3, 4)), pc.vector([1, 2, 3]), pc.IdentityMatrix(3),
                pc.TriangularMatrix(5, dtype="int16"), pc.matrix(np.ones((3, 3)) * (1 + 1j)).T):
        q = tmp_path / "m.pycauset"
        pc.save(obj, q)
        np.testing.assert_array_equal(to_np(pc.load(q)), to_np(obj))
# Plus the test_3_9_C3 change (ValueError by default; the PyCausetStorageWarning under verify=False). Checked: on pkg_current this test and the changed C3 fail; on a package copy with p45c+p46c+p47c (Python files) both pass.