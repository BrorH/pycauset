"""The bound of each read class (include/pycauset/core/ReadBound.hpp; LAYER_ENFORCEMENT.md §4.2): the
third link of measured <= predicted <= bound.

These pin the formulas' shape, so a change that loosens one is seen here: Once is the strictest and
does not depend on the room; every class equals Once while what it holds fits; past the room the
bound grows with (what must be held together) / room and never falls as the room shrinks; a result
is never swept; the union of classes is the largest of theirs.
"""
import pycauset as pc

import pytest

bound = pc._native._bound
GB = 1 << 30
ROOMS = [GB // 8, GB // 2, GB, 4 * GB, 16 * GB, 64 * GB]


def test_once_reads_each_operand_once_and_writes_the_result_once_at_any_room():
    for room in ROOMS:
        assert bound([], [3 * GB, 5 * GB], 2 * GB, room) == (8 * GB, 2 * GB)


def test_an_unknown_class_is_refused():
    with pytest.raises(ValueError):
        bound(["twice"], [GB], GB, GB)


@pytest.mark.parametrize("reads", [["product"], ["factor"], ["iterative"], ["factor", "iterative"]])
def test_every_class_is_once_while_what_it_holds_fits(reads):
    n = 20_000 * 20_000 * 8  # 3.2 GB
    got = bound(reads, [n, n], n, 8 * GB, result_rows=20_000, factor=n, applied=n, blocks=50)
    assert got == bound([], [n, n], n, 8 * GB)


@pytest.mark.parametrize("reads,kw", [
    (["product"], {}),
    (["factor"], {"factor": 23 * GB, "applied": 23 * GB}),
    (["iterative"], {"blocks": 40}),
])
def test_past_the_room_the_bound_grows_as_the_room_shrinks(reads, kw):
    a = 23 * GB  # n = 54,000, float64
    prev = None
    for room in sorted(ROOMS, reverse=True):
        r, w = bound(reads, [a, a] if reads == ["product"] else [a], a, room, result_rows=54_000, **kw)
        if prev is not None:
            assert r >= prev[0] and w >= prev[1]
        prev = (r, w)
    assert prev[0] > bound([], [a, a] if reads == ["product"] else [a], a, ROOMS[0])[0]


def test_product_holds_the_smallest_and_sweeps_one_other():
    a, b, c = 40 * GB, 10 * GB, 20 * GB  # B smallest: held in column parts, A swept
    r, w = bound(["product"], [a, b], c, 4 * GB, result_rows=1000)
    k = 3  # ceil(10 / 4)
    assert r == k * a + b
    assert w == c + k * 1000 * 4096  # C written once, in k column groups
    # C smallest: the smaller of A and B is swept, the result written once.
    r, w = bound(["product"], [40 * GB, 30 * GB], 10 * GB, 4 * GB)
    assert (r, w) == (40 * GB + 3 * 30 * GB, 10 * GB)


def test_the_inverse_keeps_its_factor_while_it_fits_and_never_sweeps_its_result():
    f = 23 * GB
    assert bound(["factor"], [f], f, 24 * GB, factor=f, applied=f) == (f, f)
    r, w = bound(["factor"], [f], f, 8 * GB, result_rows=54_000, factor=f, applied=f)
    k = g = 3
    assert r == f + f * ((k - 1) / 2 + 2 + g)
    assert w == f + 2 * f + g * 54_000 * 4096


def test_the_union_of_classes_is_the_largest_of_theirs():
    a = 23 * GB
    kw = dict(result_rows=54_000, factor=a, applied=a, blocks=40)
    both = bound(["factor", "iterative"], [a], a, 4 * GB, **kw)
    one = [bound([c], [a], a, 4 * GB, **kw) for c in ("factor", "iterative")]
    assert both == (max(x[0] for x in one), max(x[1] for x in one))


def test_every_class_of_the_operator_table_has_a_bound():
    names = {c for _, _, reads, *_ in pc._native._operators() for c in reads}
    for c in names:
        bound([c], [GB], GB, GB)


def test_a_kept_factor_applied_in_groups_allows_their_edge_pages():
    """While the factor fits, what it is applied to goes in groups of the room beside it: the
    result written once, in that many column groups (their edge pages in every row)."""
    f = 23 * GB
    room = f + 10 * GB  # room beside the factor: 10 GB, so 3 groups of the 23 GB result
    r, w = bound(["factor"], [f], f, room, result_rows=54_000, factor=f, applied=f)
    assert r == f
    assert w == f + 3 * 54_000 * 4096
