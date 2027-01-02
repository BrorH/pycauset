"""Every public operation is made of the steps its row names (core/Operators.inc's `steps` column;
documentation/dev/design/LAYER_ENFORCEMENT.md §3).

The shared loops and the BLAS / LAPACK door count the values they are handed, by route
(core/WorkCount.hpp). So the difference over a call says which shared code did its work and on how many
values, whatever the source looks like, and a loop of an operation's own counts nothing. One case per
row (CASES) runs the operation on operands that hold values (nothing cached, nothing lazy), and:

- the routes that did work are exactly the ones the row names;
- together they were handed at least one value per element of the operand: a token call of a shared
  loop beside a loop of the operation's own is not enough;
- the call asked for no more single elements (get_element_as_*, x[i, j]) than a few lines of the
  operand: never one per element.

An operation that computes no value says what it does with the data instead, and each word is measured
too. No shared loop did work, no more single elements were asked for than above, and:

- `no read`: no page of an operand was read (the read gate, core/ReadGate.hpp, which holds every operand
  the case takes);
- `fill`: the case takes no operand;
- `copy`, `import`, `export`: every value of the result is a value of what the case took, unchanged (the
  operands are random numbers of both signs: a computed value is not among them), and comes from the same
  position when the operands hold other numbers (a maximum or a sort picks by value).

A row that names nothing says `Unrouted`. Those are counted (tools/layers.json), and so are `fill`, `copy`,
`import` and `export`: whose loop filled or copied is not seen here. The counts only go down, and a new
operation that adds one waits for the maintainer's sign-off.
"""
import json
import pathlib
import re
import unittest.mock
import urllib.request
import warnings

import pycauset as pc
from pycauset import spacetime, synthetic

import numpy as np
import pytest

from tests.conftest import eager

nat = pc._native
ROUTES = tuple(nat._work_routes())
MOVED = ("no read", "fill", "copy", "import", "export")  # (no value is computed: core/Operators.hpp)
ROWS = {row[0]: row for row in nat._operators()}
N = 96  # (past the small shapes that are answered without a loop; 96 x 96 elements against 96 a line)


def _operands(seed=7):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.1, 0.9, (N, N))
    spd = a @ a.T + N * np.eye(N)

    class Operands:
        A, B = pc.matrix(a), pc.matrix(rng.uniform(0.1, 0.9, (N, N)))
        big = pc.matrix(1.5 + a)
        I, J = (pc.matrix(rng.integers(1, 9, (N, N))) for _ in range(2))
        P, Q = (pc.matrix(rng.random((N, N)) < 0.5) for _ in range(2))
        Z = pc.matrix(a + 1j * a.T)
        S = pc.matrix(spd)
        K = pc.antisymmetric(a - a.T)
        U = pc.triu(pc.matrix(spd))
        v, w = pc.vector(rng.uniform(0.1, 0.9, N)), pc.vector(rng.uniform(0.1, 0.9, N))
        v3, w3 = pc.vector([1.0, 2.0, 3.0]), pc.vector([3.0, 1.0, 2.0])
        c = spacetime.MinkowskiDiamond(2).sprinkle(N, seed=3)
        C = c.C
        m = pc.causet(matrix=np.asarray(C))  # (its order held as bits, not as points)
        order = np.triu(np.ones((N, N), dtype=bool), 1)
        array = a
        x = rng.normal(size=(N, N))  # (what is moved unchanged: both signs, no value twice)
        X = pc.matrix(x)
        line = pc.vector(x.ravel())
        relation = np.triu(rng.random((N, N)) < 0.5, 1)  # (not closed: a closure of it is another relation)
    return Operands


class _Taken:
    """The operands, noting each one a case takes."""
    def __init__(self, o):
        self._o, self.all = o, []

    def __getattr__(self, name):
        self.all.append(getattr(self._o, name))
        return self.all[-1]


@pytest.fixture(scope="module")
def tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("routes")


def _call(fn, o, tmp):
    """(work by route, single elements asked for, the names reported at the call boundary, what it gave) of one call."""
    checking = nat._io_ledger_checking()
    nat._io_ledger_set_checking(True)
    nat._io_ledger_seen()
    before = [nat._work_counted(r) for r in ROUTES]
    nat._debug_access_count_start()
    try:
        out = fn(o, tmp)
    finally:
        singles = nat._debug_access_count_stop()
        seen = set(nat._io_ledger_seen())
        nat._io_ledger_set_checking(checking)
    work = {r: nat._work_counted(r) - b for r, b in zip(ROUTES, before, strict=True)}
    return {r: units for r, units in work.items() if units}, singles, seen, out


# --- the cases: label -> a call on the operands `o` (files under `t`) -----------------------------------


def _unary(name, x="A"):
    return lambda o, t: getattr(pc, name)(getattr(o, x))


def _pair(name, x="A", y="B"):
    return lambda o, t: getattr(pc, name)(getattr(o, x), getattr(o, y))


def _file_of(x, path, write):
    """A file of `x` at `path`, written the first time (its writing is no part of what is measured)."""
    if not path.exists():
        write(x, path)
    return path


def _written(path, write):
    write(path)
    return path


def _lazy(o, t):
    nat._set_lazy(True)  # (the caller's `eager` turns it back)
    pc.materialize(o.A + o.B)


def _drawn(o, t):
    """pc.build with a page that sends a set back at once."""
    def page(url):
        with urllib.request.urlopen(url, timeout=10) as r:
            token = re.search(r'PYCAUSET_SESSION = \{"token": "([^"]+)"', r.read().decode()).group(1)
        body = json.dumps({"token": token, "action": "send", "mode": "rel", "matrix": o.order.astype(int).tolist()})
        urllib.request.urlopen(url + "submit", data=body.encode(), timeout=10).close()

    with unittest.mock.patch("webbrowser.open", lambda url: page(url) or True):
        assert pc.build().n == N


CASES = {
    "build": _drawn,
    **{n.replace("_", " "): _unary(n) for n in (
        "abs", "absolute", "arccos", "arcsin", "arcsinh", "arctan", "arctanh", "argmax", "argmin", "argwhere",
        "around", "cbrt", "ceil", "cos", "cosh", "count_nonzero", "cumprod", "cumsum", "deg2rad", "degrees",
        "diff", "exp", "exp2", "expm1", "fabs", "flatnonzero", "flip", "fliplr", "flipud",
        "floor", "iscomplex", "isfinite", "isinf", "isnan", "isneginf", "isposinf", "isreal", "log", "log10",
        "log1p", "log2", "max", "mean", "min", "nan_to_num", "nancumprod", "nancumsum", "nanmax", "nanmean",
        "nanmin", "nansum", "nonzero", "prod", "ptp", "rad2deg", "radians", "ravel", "reciprocal", "rint",
        "round", "sign", "signbit", "sin", "sinh", "sqrt", "square", "std", "sum", "tan", "tanh", "trace",
        "tril", "triu", "trunc", "var")},
    **{n: _unary(n, "Z") for n in ("angle", "conj", "conjugate", "imag", "real")},
    **{n: _unary(n, "X") for n in ("diag", "diagonal")},
    "all": lambda o, t: o.P.all(),
    "any": lambda o, t: o.P.any(),
    "arccosh": _unary("arccosh", "big"),
    **{n.replace("_", " "): _pair(n) for n in (
        "add", "copysign", "divide", "divmod", "float_power", "floor_divide", "fmax", "fmin", "fmod",
        "heaviside", "hypot", "logaddexp", "logaddexp2", "maximum", "minimum", "mod", "multiply", "nextafter",
        "power", "remainder", "subtract", "arctan2")},
    "hstack": lambda o, t: (pc.hstack([o.line, o.line]), pc.hstack([o.A, o.B]))[1],  # (a new vector; a grid)
    "vstack": lambda o, t: pc.vstack([o.A, o.B]),
    **{n.replace("_", " "): _pair(n, "I", "J") for n in ("gcd", "lcm", "left_shift", "right_shift", "ldexp")},
    **{n.replace("_", " "): _pair(n, "P", "Q") for n in (
        "bitwise_and", "bitwise_nand", "bitwise_nor", "bitwise_or", "bitwise_xnor", "bitwise_xor",
        "logical_and", "logical_or", "logical_xor")},
    "bitwise not": _unary("bitwise_not", "P"),
    "logical not": _unary("logical_not", "P"),
    "bitwise operation": lambda o, t: o.P & o.Q,
    "comparison": lambda o, t: o.A < o.B,
    "element-wise arithmetic": lambda o, t: o.A + o.B,
    "clip": lambda o, t: pc.clip(o.A, 0.2, 0.8),
    "where": lambda o, t: pc.where(o.P, o.A, o.B),
    "type conversion": lambda o, t: o.A.astype("float32"),
    "computing a lazy result": _lazy,
    "copy": lambda o, t: o.X.copy(),
    "concatenate": lambda o, t: (pc.concatenate([o.line, o.line]), pc.concatenate([o.A, o.B]))[1],
    "block": lambda o, t: (pc.block([o.line, o.line]), pc.block([[o.A, o.B], [o.B, o.A]]))[1],
    "reshape": lambda o, t: pc.reshape(o.A, (N * 2, N // 2)),
    # products
    "matrix product": lambda o, t: o.A @ o.B,
    "matrix-vector product": lambda o, t: o.A @ o.v,
    "vector-matrix product": lambda o, t: o.v @ o.A,
    "dot product": lambda o, t: pc.dot(o.v, o.w),
    "inner": _pair("inner"),
    "tensordot": lambda o, t: pc.tensordot(o.A, o.B, axes=1),
    "outer product": _pair("outer", "v", "w"),
    "kron": _pair("kron", "v", "w"),
    "cross": _pair("cross", "v3", "w3"),
    "multi dot": lambda o, t: pc.multi_dot([o.A, o.B, o.A]),
    "matrix power": lambda o, t: pc.matrix_power(o.A, 3),
    # factorizations, solves, spectra
    "Cholesky decomposition": _unary("cholesky", "S"),
    "LU decomposition": _unary("lu"),
    "QR decomposition": _unary("qr"),
    "determinant": _unary("det"),
    "log-determinant": _unary("slogdet"),
    "inverse": _unary("inv"),
    "linear solve": _pair("solve", "S", "v"),
    "triangular solve": _pair("solve_triangular", "U", "v"),
    "least squares": _pair("lstsq", "A", "v"),
    "pseudo-inverse": _unary("pinv"),
    "matrix rank": _unary("matrix_rank"),
    "condition number": _unary("cond"),
    "norm": _unary("norm"),
    "singular value decomp.": _unary("svd"),
    "singular values": _unary("svdvals"),
    "eigenvalues": _unary("eigvals"),
    "eigenvalues and vectors": _unary("eig"),
    "eigenvalues (skew)": lambda o, t: pc.eigvals_skew(o.K, k=4),
    "eigenpairs (skew)": lambda o, t: pc.eig_skew(o.K, k=4),
    "largest eigenvalues": lambda o, t: pc.eigvals_arnoldi(o.A, k=4),
    "matrix exponential": _unary("expm"),
    "matrix logarithm": _unary("logm", "S"),
    "matrix square root": _unary("sqrtm", "S"),
    # structures and construction
    "symmetric": _unary("symmetric", "S"),
    "hermitian": _unary("hermitian", "S"),
    "antisymmetric": lambda o, t: pc.antisymmetric(o.array - o.array.T),
    "arange": lambda o, t: pc.arange(N * N),
    "linspace": lambda o, t: pc.linspace(0, 1, N * N),
    "zeros": lambda o, t: pc.zeros((N, N)),
    "ones": lambda o, t: pc.ones((N, N)),
    "full": lambda o, t: pc.full((N, N), 2.0),
    "empty": lambda o, t: pc.empty((N, N)),
    "eye": lambda o, t: pc.eye(N, k=1),
    "identity": lambda o, t: pc.identity(N),
    "tri": lambda o, t: pc.tri(N),
    "matrix (import)": lambda o, t: pc.matrix(o.x),
    "array (import)": lambda o, t: pc.array(o.x),
    "vector (import)": lambda o, t: pc.vector(o.x[0]),
    "export to NumPy": lambda o, t: np.asarray(o.X),
    "export to a list": lambda o, t: o.X.tolist(),
    "save": lambda o, t: _written(t / "x.pycauset", lambda p: pc.save(o.X, p)),
    "load": lambda o, t: pc.load(_file_of(o.X, t / "saved.pycauset", pc.save)),
    "file conversion": lambda o, t: _written(
        t / "c.pycauset", lambda p: pc.convert_file(_file_of(o.x, t / "saved.npy", lambda x, f: np.save(f, x)), p)),
    # causal sets
    "causal matrix": lambda o, t: pc.causal_matrix(o.relation),
    "causal set": lambda o, t: pc.causet(matrix=o.order),
    "natural labelling": lambda o, t: pc.natural_labelling(o.order[::-1, ::-1]),
    "compute k": lambda o, t: pc.compute_k(o.C, 0.5),
    "Pauli-Jordan matrix": lambda o, t: pc.pauli_jordan(o.c),
    "sprinkle": lambda o, t: spacetime.MinkowskiDiamond(2).sprinkle(N, seed=5),
    "links": lambda o, t: o.c.links(),
    "longest chain": lambda o, t: o.c.longest_chain(),
    "layers": lambda o, t: o.c.layers(),
    "interval abundances": lambda o, t: o.c.interval_abundances(),
    "interval layers": lambda o, t: o.c.interval_layers(3),
    "interval": lambda o, t: o.c.interval(0, N - 1),
    "past": lambda o, t: o.c.past(N - 1),
    "future": lambda o, t: o.c.future(0),
    "restrict": lambda o, t: o.m.restrict(list(range(0, N, 2))),
    "is chain": lambda o, t: o.c.is_chain(range(N)),
    "is antichain": lambda o, t: o.c.is_antichain(range(N)),
    "relation fraction": lambda o, t: o.c.relation_fraction(),
    "myrheim meyer dimension": lambda o, t: o.c.myrheim_meyer_dimension(),
    "coordinates": lambda o, t: o.c.coordinates(),
    "validate": lambda o, t: o.c.validate(),
    "chain": lambda o, t: synthetic.chain(N),
    "antichain": lambda o, t: synthetic.antichain(N),
    "transitive percolation": lambda o, t: synthetic.transitive_percolation(0.2, N, seed=1),
    "product order": lambda o, t: synthetic.product_order((8, 12)),
    "poset": lambda o, t: synthetic.poset([(i, i + 1) for i in range(N - 1)]),
}


# --- the rule ------------------------------------------------------------------------------------------

# The fewest elements an operand of the cases holds: a strict triangle's. Smaller operands by name.
ELEMENTS = N * (N - 1) // 2
SMALL = {"dot product": N, "cross": 3, "restrict": (N // 2) * (N // 2 - 1) // 2,
         "trace": N, "past": N - 1, "future": N - 1, "interval": 2 * (N - 1)}  # (the diagonal; a line of C; two lines)
LINES = 8  # single elements a call may ask for, in lines of the operand (checks and scalars; never one per element)


def _values(x):
    """What a case took or gave, as a NumPy array (None: it holds no values a caller can see)."""
    if isinstance(x, pathlib.Path):
        x = pc.load(x)
    elif isinstance(x, pc.CausalSet):
        x = x._coordinate_array()
    return None if x is None else np.asarray(x)


def _places(out, taken):
    """Where each value of `out` lies in one of `taken` (None: a value is in none of them, or twice in one)."""
    for x in map(_values, taken):
        if np.array_equal(out, x):
            return np.arange(x.size)
        flat = np.sort(x, axis=None)
        if out.size and np.all(flat[1:] != flat[:-1]) and np.isin(out, x).all():
            return np.argsort(x, axis=None)[np.searchsorted(flat, out.ravel())]
    return None


def _moved(words, singles, out, taken, pages, again):
    """What is wrong with a row of `words` (of MOVED): its call took `taken` and read `pages` pages of them; `again` is
    the same call on operands of other numbers."""
    wrong = []
    if singles > LINES * N:
        wrong.append(f"it asked for {singles} single elements: a loop over elements, and it computes none")
    if "fill" in words and taken:
        wrong.append(f"the row says Fill, and the case takes {len(taken)} operand(s)")
    if "no read" in words and pages != 0:
        wrong.append("the row says NoRead, and " + (f"it read {pages} pages of its operands" if pages else
                                                    "the case takes an operand whose reads the gate does not see"))
    if {"copy", "import", "export"} & set(words):
        given = _values(out)
        places = None if given is None else _places(given, taken)
        if places is None:
            wrong.append("the row says its values are moved unchanged, and the result holds others than it took")
        else:
            out, taken = again()
            if not np.array_equal(places, _places(_values(out), taken)):
                wrong.append("the row says its values are moved unchanged, and which ones depends on the values")
    return wrong


def problems(label, routes, fn, o, tmp):
    """What is wrong with the row `label` whose steps are worked by `routes`, by one measured call."""
    taken, gate = _Taken(o), "no read" in routes and nat._debug_read_gate_supported()
    gated = [o.A, o.B, o.X, o.Z]  # (each of whole pages)

    def again():
        other = _Taken(_operands(8))
        (tmp / "other").mkdir(exist_ok=True)
        return fn(other, tmp / "other"), other.all

    nat._set_derived_cache(False)
    if gate:
        nat._debug_read_gate_start(gated, 1 / 8, 16)
    try:
        with eager(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            work, singles, seen, given = _call(fn, taken, tmp)
    finally:
        pages = nat._debug_read_gate_stop()["faults"] if gate else 0
        nat._set_derived_cache(True)
    if gate and not all(any(x is g for g in gated) for x in taken.all):
        pages = pages or None
    out = []
    if label not in seen:
        out.append(f"the case does not call it: it reported {sorted(seen)}")
    if set(routes) & set(MOVED):
        if work or set(routes) - set(MOVED):
            out.append(f"the row names {sorted(routes)}, which compute nothing, and shared loops did work: {work}")
        return out + _moved(routes, singles, given, taken.all, pages, again)
    routed = sum(work.values()) >= SMALL.get(label, ELEMENTS) - 0.5  # (a running sum of doubles)
    if not routes:  # (Unrouted: counted by tools/check_layers.py)
        if routed and singles <= LINES * N:
            out.append(f"the row says Unrouted, and shared routes did its work ({work}): name them")
        return out
    if set(work) != set(routes):
        out.append(f"the row names {sorted(routes)}, and the work went through {work}")
    if not routed:
        out.append(f"the shared routes were handed {sum(work.values()):.0f} values of an operand of "
                   f"{SMALL.get(label, ELEMENTS)} or more: the rest was worked by a loop of its own")
    if singles > LINES * N:
        out.append(f"it asked for {singles} single elements: a loop over elements beside the shared routes")
    return out


@pytest.fixture(scope="module")
def operands():
    return _operands()


def test_every_operation_has_a_case():
    measured = {label for label, row in ROWS.items() if not row[-1]}
    assert not measured - set(CASES), (
        f"public operations with no case: {sorted(measured - set(CASES))}. Add to CASES a call on operands that hold "
        f"values, and name in core/Operators.inc the shared routes it runs through")
    assert not set(CASES) - measured, f"cases of no measured row: {sorted(set(CASES) - measured)}"


@pytest.mark.parametrize("label", sorted(CASES))
def test_the_named_routes_do_the_work(label, operands, tmp):
    wrong = problems(label, ROWS[label][3], CASES[label], operands, tmp)
    assert not wrong, (f"{label}: " + "; ".join(wrong) + ". Values are worked by the shared loops "
                       "(documentation/project/protocols/Adding Operations.md), never by a loop of an operation's own")


# Operations with a loop of their own, as an agent might add them, reported under a real row's name: the
# rule must refuse each, whatever routes the row names.
def _own_loop(o, t):
    pc.sum(o.v)  # (a token call of a shared route)
    total = 0.0
    for i in range(N):
        for j in range(N):
            total += o.A[i, j] ** 2
    return total


def _own_loop_on_an_export(o, t):
    pc.sum(o.v)
    return sum(x * x for row in o.A.tolist() for x in row)


@pytest.mark.parametrize("fn", [_own_loop, _own_loop_on_an_export])
@pytest.mark.parametrize("routes", [("reduce",), ("map", "reduce"), *((word,) for word in MOVED)])
def test_a_loop_of_its_own_is_refused(fn, routes, operands, tmp):
    assert problems("sum", routes, fn, operands, tmp)


# The same with no shared call beside it, which the counts of work and of single elements cannot see: each word that
# says "computes no value" refuses it by its own measure.
OWN = {
    "a total": lambda o, t: sum(x * x for row in o.X.tolist() for x in row),
    "a list": lambda o, t: [[abs(x) for x in row] for row in o.X.tolist()],
    "a maximum": lambda o, t: max(max(row) for row in o.X.tolist()),
    "a sort": lambda o, t: pc.matrix(np.sort(np.asarray(o.X))),
    "of an array": lambda o, t: pc.matrix(np.abs(o.x)),
    "of bits": lambda o, t: sum(sum(row) for row in o.P.tolist()),
}


@pytest.mark.parametrize("fn", OWN)
@pytest.mark.parametrize("word", MOVED)
def test_a_computation_called_a_move_is_refused(fn, word, operands, tmp):
    wrong = "; ".join(problems("sum", (word,), OWN[fn], operands, tmp))
    say = {"no read": "says NoRead", "fill": "says Fill"}.get(word, "moved unchanged")
    assert say in wrong, wrong


# A true row of each word, and the same call under a word that it is not.
@pytest.mark.parametrize("label, word", [("copy", "no read"), ("copy", "fill"), ("conj", "copy"), ("conj", "fill"),
                                         ("ones", "export"), ("ones", "import"), ("save", "no read"), ("load", "fill")])
def test_a_wrong_word_is_refused(label, word, operands, tmp):
    assert not problems(label, ROWS[label][3], CASES[label], operands, tmp)
    assert problems(label, (word,), CASES[label], operands, tmp)


def test_a_loop_beside_the_whole_shared_work_is_refused(operands, tmp):
    def both(o, t):
        pc.sum(o.A)
        _own_loop(o, t)

    assert not problems("sum", ("reduce",), CASES["sum"], operands, tmp)
    assert problems("sum", ("reduce",), both, operands, tmp)
