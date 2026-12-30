"""A reduction's value never depends on where its operand lives (MEMORY_PLAN.md §3.4): the split of
a line reduction (panels, blocks of rows, the spans an accumulator takes, the route of a packed
kind's rows) is the shape's alone, so a float product, a sum of squares or squared deviations,
whose last bits follow how its sums are grouped, is the same bit for bit in RAM and in a file.
var(A, axis=0) of a dense n = 4096 float64 differed in 3,263 of its columns (the file's one panel
set other row blocks and tiles), var(S, axis=1) of a symmetric one below n = 6,144 (a file took the
stored rows, RAM whole rows)."""

import hashlib

import pycauset as pc

import numpy as np
import pytest

nat = pc._native


def _placed(request, make):
    previous = nat._set_thread_placement(request)
    try:
        return make()
    finally:
        nat._set_thread_placement(previous)


def _pair(make):
    ram = _placed(-2, make)  # (kInRam: in RAM whatever the room, CI's sanitizer runner too)
    file = _placed(1, make)  # (every new matrix in a file)
    assert ram.backing_file in ("", ":memory:") and file.backing_file not in ("", ":memory:")
    return ram, file


@pytest.fixture(scope="module")
def operands():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((1500, 1500))
    s = rng.standard_normal((1100, 1100))
    s = s + s.T
    f32 = rng.standard_normal((2100, 2100)).astype(np.float32)
    return {"dense": _pair(lambda: pc.matrix(a)), "float32": _pair(lambda: pc.matrix(f32)),
            "symmetric": _pair(lambda: pc.symmetric(s))}


@pytest.mark.parametrize("kind", ["dense", "float32", "symmetric"])
@pytest.mark.parametrize("op", ["var", "std", "prod", "argmax", "sum"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("view", ["plain", "T"])
def test_a_line_reduction_is_the_same_in_ram_and_in_a_file(operands, kind, op, axis, view):
    ram, file = operands[kind]
    f = getattr(pc, op)
    get = (lambda m: m) if view == "plain" else (lambda m: m.T)
    r, d = np.asarray(f(get(ram), axis=axis)), np.asarray(f(get(file), axis=axis))
    np.testing.assert_array_equal(r.view(np.uint8), d.view(np.uint8))  # (bit for bit; nan too)


@pytest.fixture(scope="module")
def packed():
    # An integer operand's var / std are double sums (grouped as the route goes); a complex factor
    # other than +-1 multiplies, so k * mirror(x) and mirror(k * x) differ in a zero's sign.
    rng = np.random.default_rng(4)
    i = rng.integers(-40, 40, (900, 900)).astype(np.int16)
    z = rng.standard_normal((700, 700)) + 1j * rng.standard_normal((700, 700))
    z[rng.random((700, 700)) < 0.3] = 0
    return {"int16 symmetric": _pair(lambda: pc.symmetric((i + i.T).astype(np.int16))),
            "int16 antisymmetric": _pair(lambda: pc.antisymmetric((i - i.T).astype(np.int16))),
            "complex antisymmetric": _pair(lambda: pc.antisymmetric(z - z.T)),
            "complex hermitian": _pair(lambda: pc.hermitian(z + z.conj().T))}


PACKED_CASES = ([(k, o) for k in ("int16 symmetric", "int16 antisymmetric") for o in ("var", "std")] +
                [(k, o) for k in ("complex antisymmetric", "complex hermitian") for o in ("max", "min", "ptp")])


@pytest.mark.parametrize("kind,op", PACKED_CASES)
@pytest.mark.parametrize("axis", [0, 1])
def test_a_packed_line_reduction_is_the_same_in_ram_and_in_a_file(packed, kind, op, axis):
    ram, file = packed[kind]
    f = getattr(pc, op)
    k = 2.5 if kind.startswith("complex") else 1
    r, d = np.asarray(f(ram * k, axis=axis)), np.asarray(f(file * k, axis=axis))
    np.testing.assert_array_equal(r.view(np.uint8), d.view(np.uint8))


def test_a_file_s_columns_are_read_in_runs_of_its_rows(operands):
    # (A file's parts: blocks of rows by whole panels 32 KB of a row wide, the split the RAM
    # operand's; in RAM a part a panel: the read gate's budget, tests/atlas/reads.py.)
    ram, file = operands["float32"]
    for m, logged in ((file, True), (ram, False)):
        nat._set_derived_cache(False)
        nat._debug_kernel_log_start()
        try:
            pc.argmax(m, axis=0)
        finally:
            log = list(nat._debug_kernel_log_stop())
            nat._set_derived_cache(True)
        assert ("reduce.columns: a file's runs" in log) == logged, log


@pytest.mark.parametrize("kind", ["symmetric", "complex antisymmetric", "complex hermitian", "complex skew_hermitian",
                                  "complex symmetric"])
@pytest.mark.parametrize("p", [1, 2, 3, 0.5, -1, np.inf])
@pytest.mark.parametrize("axis", [0, 1])
def test_a_packed_p_norm_is_the_same_in_ram_and_in_a_file(packed, operands, kind, p, axis):
    """Catalog 682: norm(S, 3, axis=1) of a packed kind below n = 6,144 differed by 1 ulp in 13 of
    64 entries (a file took the stored rows, RAM whole rows): |x|^p's sum is mirror-blind, and that
    exempted it from the shared route though its last bits follow the grouping."""
    rng = np.random.default_rng(6)
    z = rng.standard_normal((300, 300)) + 1j * rng.standard_normal((300, 300))

    def skew_hermitian():
        m = pc.SkewHermitianMatrix(300)
        m[:, :] = z - z.conj().T
        return m

    pairs = {"symmetric": lambda: operands["symmetric"],
             "complex antisymmetric": lambda: packed["complex antisymmetric"],
             "complex hermitian": lambda: packed["complex hermitian"],
             "complex skew_hermitian": lambda: _pair(skew_hermitian),
             "complex symmetric": lambda: _pair(lambda: pc.symmetric(z + z.T))}
    ram, file = pairs[kind]()
    r, d = np.asarray(pc.norm(ram, p, axis=axis)), np.asarray(pc.norm(file, p, axis=axis))
    np.testing.assert_array_equal(r.view(np.uint8), d.view(np.uint8))


@pytest.mark.parametrize("cols", [1, 2, 5, 7, 8, 9])
@pytest.mark.parametrize("op", ["max", "min", "argmax", "argmin"])
@pytest.mark.parametrize("axis", [0, 1])
def test_a_file_backed_bool_matrix_narrower_than_a_byte_reduces(op, cols, axis):
    # A row's panel of bits under 8 columns is under a byte: a file's run count divided by its 0
    # bytes and the process died of SIGFPE (bug catalog 652; max(B, axis=0) of a 100 x 5 file).
    b = np.random.default_rng(cols).random((100, cols)) < 0.4
    file = _placed(1, lambda: pc.matrix(b))
    assert file.backing_file not in ("", ":memory:")
    np.testing.assert_array_equal(np.asarray(getattr(pc, op)(file, axis=axis)).ravel(), getattr(np, op)(b, axis=axis))


@pytest.mark.parametrize("n", [1, 2, 5, 7, 8, 9])
@pytest.mark.parametrize("op", ["max", "min", "argmax", "argmin"])
@pytest.mark.parametrize("axis", [0, 1])
def test_a_file_backed_causal_matrix_narrower_than_a_byte_reduces(op, n, axis):
    # The second bit structure that died of the same SIGFPE: a causal matrix of side under 8.
    c = np.triu(np.random.default_rng(n).random((n, n)) < 0.5, 1)
    file = _placed(1, lambda: pc.causal_matrix(c))
    assert file.backing_file not in ("", ":memory:")
    np.testing.assert_array_equal(np.asarray(getattr(pc, op)(file, axis=axis)).ravel(), getattr(np, op)(c, axis=axis))


# The sizes that fix the grouping of a float result (documentation/dev/design/STREAM_FAMILY.md): a whole matrix is
# cut into 256 parts, but none under 64 KB (they meet at 16 MB), and a symmetric line's column parts come from tiles
# of 256 rows, fewer where 2^21 values do not hold them (from n = 8,192). On both sides of each, the product's bits
# are those of the engine before the reductions shared one loop. (Products: no other operation than multiplications
# in a fixed order, so the bits are every machine's.)
def _near_one(count):
    k = np.arange(count, dtype=np.uint64) * np.uint64(2654435761) % np.uint64(4294967296)
    return (1.0 + (k % np.uint64(2049)).astype(np.float64) / 2.0**21 - 2.0**-11).astype(np.float32)


@pytest.mark.parametrize("count,want", [(4_000_000, "0x1.b1a239746212fp-1"), (4_500_000, "0x1.adb2f4057295ep-1")])
def test_a_whole_products_parts_are_the_same_below_and_above_16_mb(count, want):
    assert float(pc.prod(pc.matrix(_near_one(count).reshape(8, -1)))).hex() == want


@pytest.mark.parametrize("n,want", [(8000, "a1b63d46f69c4c98191f3b086e79c9e2"),
                                    (8400, "58eb6187e65aafe2dd4eff08ba1ad055")])
def test_a_symmetric_lines_parts_are_the_same_below_and_above_8192(n, want):
    s = pc.SymmetricMatrix(n, "float64")
    x = _near_one(2 * n).astype(np.float64)
    for i in range(n):
        s[i, i:] = x[i : i + n - i]
    r = np.asarray(pc.prod(s, axis=0))
    assert hashlib.md5(r.astype("<f8").tobytes()).hexdigest() == want
