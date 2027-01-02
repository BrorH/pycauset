"""The table of public operations (include/pycauset/core/Operators.inc; LAYER_ENFORCEMENT.md §3):
every name the package can report at the call boundary has a row, and every row is one of them.

A new public function, method or operator fails here until it has a row. Its steps read
once unless a style says more, and saying more takes the maintainer's label (tools/check_pr_rules.py), so a new
operation is held to one read of each operand and one write of its result from its first commit.
"""
import inspect
import pathlib
import sys
import unittest.mock
import warnings

import pycauset as pc
from pycauset import spacetime, synthetic
from pycauset._internal.api import binary, ufuncs

import numpy as np

native = pc._native
ROWS = native._operators()
TABLE = {label: (reads, exempt) for label, _, reads, _, exempt in ROWS}
CORE = {label for label, core, _, _, _ in ROWS if core}

# The labels the engine itself gives operators and exports (core::OperationName in src/): held equal
# to the sources by tools/check_layers.py, which also requires a row for each.
BINDING = {"bitwise operation", "power", "element-wise arithmetic", "comparison", "vector-matrix product",
           "matrix-vector product", "matrix product", "export to NumPy", "computing a lazy result"}


def _wrapped_labels() -> dict[str, str]:
    """label -> one public name that reports it (every wrapper operation_names.install made)."""
    out: dict[str, str] = {}

    def take(owner: str, members) -> None:
        for name, fn in members:
            if getattr(fn, "__pycauset_named__", False):
                closure = inspect.getclosurevars(fn).nonlocals
                out.setdefault(closure["cname"].decode(), f"{owner}{name}")

    take("pc.", vars(pc).items())
    take("pc.synthetic.", vars(synthetic).items())
    for owner in (pc.CausalSet, spacetime._Space, *spacetime._SPACES.values(), native.MatrixBase, native.VectorBase):
        take(f"{owner.__name__}.", vars(owner).items())
    return out


def test_every_public_operation_has_a_row():
    missing = {label: name for label, name in _wrapped_labels().items() if label not in TABLE}
    assert not missing, (
        f"public operations with no row in include/pycauset/core/Operators.inc: {missing}. Add "
        f'ROW("<label>", Rest, <its steps>, "") in sorted order: once is the default, and an operation that needs more '
        f"says so in its PR (LAYER_ENFORCEMENT.md §4.2)")


def test_every_row_is_a_public_operation():
    stale = sorted(set(TABLE) - set(_wrapped_labels()) - BINDING)
    assert not stale, f"rows of core/Operators.inc that no public name reports: {stale}. Remove them"


def test_the_bindings_labels_have_rows():
    assert BINDING <= set(TABLE)


def test_an_operation_reports_one_name_however_it_is_called():
    """NumPy's ufuncs on a PyCauset operand, the operators and the exports report labels of the
    table (np.floor_divide(M, 2) reported "floor_divide" beside pc.floor_divide's "floor divide")."""
    a = pc.matrix(np.arange(16.0).reshape(4, 4) + 1)
    i = pc.matrix(np.arange(16).reshape(4, 4) + 1)
    b = pc.matrix(np.eye(4, dtype=bool))
    c = pc.matrix((np.arange(16.0).reshape(4, 4) + 1) * (1 + 1j))
    v = pc.vector(np.arange(4.0))
    names = set(ufuncs.FUNCTIONS) | set(ufuncs.PREDICATES) | set(binary.FUNCTIONS) | {
        "negative", "positive", "invert", "add", "subtract", "multiply", "divide", "power", "matmul", "remainder",
        "equal", "less", "bitwise_and", "bitwise_or", "bitwise_xor", "conjugate", "divmod"}
    calls = 0
    native._io_ledger_seen()
    native._io_ledger_start()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in sorted(names):
                for args in ((a,), (a, a), (i,), (i, i), (b,), (b, b), (a, 2), (i, 2), (c,)):
                    try:
                        getattr(np, name)(*args)
                        calls += 1
                    except (TypeError, ValueError, OverflowError):
                        pass  # (not this ufunc's arity or dtypes)
            np.round(a, 1), np.clip(a, 0, 3), np.where(a > 2, a, 0), np.nan_to_num(a), np.angle(c)
            a @ a, a @ v, v @ a, a + a, a < a, b & b, a ** 2, np.asarray(a), -a, abs(a), ~b, a % 2, a // 2
    finally:
        native._io_ledger_stop()
    seen = set(native._io_ledger_seen())
    assert calls > 300 and len(seen) > 60
    assert not seen - set(TABLE), f"reported at the call boundary with no row: {sorted(seen - set(TABLE))}"


def test_the_layer_check_reads_every_row():
    """tools/check_layers.py counts the rows from the source: one written so that it does not see it (a space before
    ROW, a macro of its own) would be in no count."""
    root = pathlib.Path(__file__).resolve().parents[2]
    with unittest.mock.patch.object(sys, "path", [str(root / "tools"), *sys.path]):
        import check_layers
    read = check_layers.operator_rows((root / "include/pycauset/core/Operators.inc").read_text())
    assert [row[0] for row in read] == [row[0] for row in ROWS]


def test_rows_answer_every_column():
    classes = {"product", "factor", "iterative"}
    for label, (reads, exempt) in TABLE.items():
        assert set(reads) <= classes, (label, reads)
        assert isinstance(exempt, str)
        assert not (exempt and reads), f"{label}: exempt from the meter and given a read class: one or the other"
    assert list(TABLE) == sorted(TABLE), "the table is sorted by label"


def test_the_default_is_once():
    """Most operations read once: the rows that say more are few, and listed here so that a reader of
    a failing run sees what changed (the count itself is held by tools/check_pr_rules.py)."""
    more = {label for label, (reads, _) in TABLE.items() if reads}
    assert TABLE["add"] == ((), "") and TABLE["sum"] == ((), "")
    assert "inverse" in more and "matrix product" in more and "eigenvalues (skew)" in more
    assert len(more) < len(TABLE) // 4


def test_the_core_tier_names_the_operations_everything_hinges_on():
    """Products, solves and inverses, eigenvalues and the causal set's own are of the core tier
    (LAYER_ENFORCEMENT.md 4.9): held to a declared cost at real size, so never exempt."""
    for label in ("matrix product", "inverse", "linear solve", "eigenvalues", "largest eigenvalues",
                  "eigenvalues (skew)", "Pauli-Jordan matrix", "causal matrix", "sprinkle", "save", "load"):
        assert label in CORE, label
    assert not {label for label in CORE if TABLE[label][1]}, "a core operation is measured: never exempt"
    assert len(CORE) < len(TABLE) // 4, "the core tier is the few that must be exact, not the default"
