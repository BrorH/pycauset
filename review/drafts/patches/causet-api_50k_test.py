

def test_booleans_are_not_elements():
    # past(True) was past(1): a bool passed operator.index.
    c = pc.causet(n=10, seed=3)
    for call in (lambda: c.past(True), lambda: c.future(np.False_), lambda: c.is_chain([True, 2])):
        with pytest.raises(TypeError, match="integer index"):
            call()
