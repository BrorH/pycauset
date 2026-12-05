

def test_a_repeated_element_is_one_element():
    # is_chain([2, 2]) was False (2 "not comparable" with itself) while is_antichain([2, 2])
    # was True; a set of elements is meant, as for [2].
    c = pc.causet(n=10, seed=3)
    C = to_np(c.C)
    assert c.is_chain([2, 2]) and c.is_antichain([2, 2]) and c.is_chain([2])
    related = bool(C[0, 2] or C[2, 0])
    assert c.is_chain([0, 2, 2, 0]) == related and c.is_antichain([0, 0, 2]) == (not related)
    assert c.is_chain([-1, 9])  # one element, once counted from the end
