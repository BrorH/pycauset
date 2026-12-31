"""An operation has one name, set at the call's boundary (core::OperationName; the labels of
core/Operators.inc), and every refusal and plan trace gives that name. No shared entry is told it, so
no path inside one can depend on it (Architecture.md, the path rule)."""
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import eager
from tests.engine import test_operation_routes as routes

nat = pc._native
SIDE = 400  # (float64: 1.3 MB, past the size below which a call makes no plan)


@pytest.fixture(scope="module")
def operands():
    side, routes.N = routes.N, SIDE
    try:
        yield routes._operands()
    finally:
        routes.N = side


def _run(label, operands, tmp_path):
    """(the refusal's text or None, the names of the plans made, in order)."""
    refused = None
    nat._debug_kernel_log_start()
    try:
        with eager(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            routes.CASES[label](operands, tmp_path)
    except MemoryError as e:
        refused = str(e)
    finally:
        log = nat._debug_kernel_log_stop()
    return refused, [line[len("plan: "):].split("; route ", 1)[0] for line in log if line.startswith("plan: ")]


@pytest.mark.parametrize("label", sorted(set(routes.CASES) - {"build"}))
def test_refusals_and_plans_carry_the_calls_own_name(label, operands, tmp_path):
    known = set(routes.ROWS)
    _, plans = _run(label, operands, tmp_path)
    assert set(plans) <= known, plans
    limit = pc.get_memory_limit()
    pc.set_memory_limit(1)
    try:
        refused, plans = _run(label, operands, tmp_path)
    finally:
        pc.set_memory_limit(limit)
    assert set(plans) <= known, plans
    if refused is not None and ": needs about " in refused:
        assert refused.split(": needs about ", 1)[0] in known | {"Export to NumPy"}, refused
    # (Thirteen of these calls, the generators, the imports and the nonzero family, still place a result with no
    # plan at this size, until the plan makes theirs too: MEMORY_PLAN.md §10; this test asks for the names only.)
    nat._io_ledger_breaches()


def test_shapes_that_do_not_broadcast_keep_their_message():
    a, b = pc.matrix(np.ones((3, 4))), pc.matrix(np.ones((2, 4)))
    tail = ": operands could not be broadcast together with shapes (3,4) and (2,4)"
    for call, name in ((lambda: a + b, "add"), (lambda: a - b, "subtract"), (lambda: a * b, "elementwise_multiply"),
                       (lambda: a / b, "elementwise_divide"), (lambda: a < b, "compare"),
                       (lambda: (a > 0) & (b > 0), "bitwise ops"), (lambda: pc.hypot(a, b), "hypot")):
        with pytest.raises(ValueError) as e:
            call()
        assert str(e.value) == name + tail
    with pytest.raises(ValueError) as e:
        pc.where(a > 0, a, b)
    assert str(e.value) == "where: operands could not be broadcast together with shapes (3,4), (3,4) and (2,4)"


def test_an_axis_reduction_the_engine_does_not_know():
    with pytest.raises(ValueError, match="unknown reduction median"):
        nat._reduce_axis(pc.matrix(np.ones((3, 4))), "median", 0)


def test_each_part_of_an_inverse_takes_its_own_decision():
    """The factor and the solve are handed their part of the inverse's plan, in whatever order or
    under whatever label they plan (it was the first part whose text matched)."""
    slab = nat._set_slab_bytes(2 << 20)
    try:
        n = 1448
        a = pc.matrix(np.random.default_rng(7).standard_normal((n, n)) + n * np.eye(n))
        nat._debug_kernel_log_start()
        try:
            pc.inv(a)
        finally:
            log = nat._debug_kernel_log_stop()
    finally:
        nat._set_slab_bytes(slab)
    parts = [line.split(" | ", 1)[1] for line in log if line.startswith("plan: ") and " | part " in line]
    assert parts == ["part lu_factor of the call's plan", "part inv of the call's plan"], log
