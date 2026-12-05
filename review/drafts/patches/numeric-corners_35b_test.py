def test_pickled_complex_float16_identity_and_unit_vector_keep_their_dtype():
    # The unpickler read the dtype off the exported array, complex64 for complex_float16 (NumPy has
    # no complex32): an identity or a unit vector came back complex_float32.
    import pickle

    for obj in (pc.identity(3, dtype="complex_float16"), pc.identity(3, dtype="complex_float16") * (2 + 1j),
                pc.UnitVector(4, 1, dtype="complex_float16")):
        back = pickle.loads(pickle.dumps(obj))
        assert type(back) is type(obj) and str(back.dtype) == "complex_float16"
        assert to_np(back).tolist() == to_np(obj).tolist()
