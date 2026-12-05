

def test_a_sprinkle_too_large_for_memory_says_how_large(monkeypatch):
    # density=1e12 (n ~ 5e11) raised MemoryError "bad allocation" with no size. The engine's
    # refusal is simulated (a real one allocates terabytes).
    import sys

    native = sys.modules["pycauset.causet"]._native

    def refuse(*args):
        raise MemoryError("bad allocation")

    monkeypatch.setattr(native, "_sprinkle", refuse)
    with pytest.raises(MemoryError, match=r"sprinkling 1000000 elements needs .* bytes"):
        pc.causet(n=10**6, seed=1)
