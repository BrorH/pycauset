

def test_order_errors_print_on_a_cp1252_console():
    # The transitivity and antisymmetry errors held the arrows and the precedes sign: printing
    # them on a cp1252 Windows console raised UnicodeEncodeError instead.
    M = np.zeros((3, 3), bool)
    M[0, 1] = M[1, 2] = True
    with pytest.raises(ValueError, match="not transitive") as info:
        pc.causet(matrix=pc.causal_matrix(M))
    str(info.value).encode("cp1252")
    sym = np.zeros((2, 2), bool)
    sym[0, 1] = sym[1, 0] = True
    with pytest.raises(ValueError, match="antisymmetric") as info:
        pc.causet(matrix=pc.matrix(sym))
    str(info.value).encode("cp1252")
