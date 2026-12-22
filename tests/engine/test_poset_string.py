"""pc.causet("a < b, ..."): a causal set from a poset string (the maintainer's rules,
documentation/guides/Causal Sets.md). Each set is compared, in the user's own names, with the
transitive closure of the relations written."""
from __future__ import annotations

import warnings

import pycauset as pc

import numpy as np
import pytest


def _relations(c):
    """The set's order as {(name, name)} in its labels."""
    C = np.asarray(pc.to_numpy(c.C), dtype=bool)
    labels = list(c.labels)
    return {(labels[i], labels[j]) for i, j in zip(*np.nonzero(C))}


def _closure(pairs):
    out = set(pairs)
    while True:
        more = {(a, d) for a, b in out for c, d in out if b == c} - out
        if not more:
            return out
        out |= more


def test_names_in_order_of_appearance_with_the_closure():
    c = pc.causet("a<b, b<c, a<d")
    assert c.labels.tolist() == ["a", "b", "c", "d"]
    assert _relations(c) == {("a", "b"), ("b", "c"), ("a", "c"), ("a", "d")}


def test_spaces_chains_and_every_symbol():
    with pytest.warns(pc.PyCausetWarning, match="strict relation"):
        c = pc.causet(" x < y <= z ,  w >= z ,v ≤ x, u ≥ w , t>u")
    written = {("x", "y"), ("y", "z"), ("z", "w"), ("v", "x"), ("w", "u"), ("u", "t")}
    assert _relations(c) == _closure(written)
    with pytest.warns(pc.PyCausetWarning, match="strict relation"):
        assert pc.causet("p ≤ q").labels.tolist() == pc.causet("p<q").labels.tolist()


def test_maintainer_example_equality():
    """"A<B, C=A, C<D": C is A, leaving A, B, D with A<B and A<D."""
    c = pc.causet("A<B, C=A, C<D")
    assert c.labels.tolist() == ["A", "B", "D"]
    assert _relations(c) == {("A", "B"), ("A", "D")}


def test_equality_names_by_the_first_named():
    c = pc.causet("q < r, s = q, r < s2, s < t")
    assert c.labels.tolist() == ["q", "r", "s2", "t"]
    assert _relations(c) == _closure({("q", "r"), ("r", "s2"), ("q", "t")})


def test_maintainer_example_integers_are_indices():
    """"1<=2,2<4,5<=1, 5<6": 7 elements (0 and 3 unrelated), relabelled naturally."""
    with pytest.warns(pc.PyCausetWarning, match="strict relation"):
        c = pc.causet("1<=2,2<4,5<=1, 5<6")
    assert c.n == 7
    labels = c.labels.tolist()
    assert sorted(labels) == list(range(7))
    assert _relations(c) == _closure({(1, 2), (2, 4), (5, 1), (5, 6)})
    np.testing.assert_array_equal(np.triu(pc.to_numpy(c.C).astype(bool)), pc.to_numpy(c.C).astype(bool))


def test_integers_already_natural_keep_range_labels():
    c = pc.causet("0 < 1, 1 < 3")
    assert c.n == 4 and c.labels == range(4)
    assert _relations(c) == {(0, 1), (1, 3), (0, 3)}


def test_integer_equality_keeps_the_lower_number():
    """3 = 1 makes one element, numbered 1 (rule 7): 3 is no element of its own, and 0, never
    named, is an element with no relations. It was an isolated fourth element, so
    "2 = 0, 2 < 1" had 3 elements and its element labelled 2 did not precede 1."""
    c = pc.causet("3 = 1, 1 < 2")
    assert c.n == 3 and c.labels.tolist() == [0, 1, 2]
    assert _relations(c) == {(1, 2)}


@pytest.mark.parametrize("text, n, relations", [
    ("1 = 0", 1, set()),
    ("2 = 0, 2 < 1", 2, {(0, 1)}),
    ("0 = 2, 1 < 2", 2, {(1, 0)}),
    ("1 = 0, 2 < 3", 3, {(2, 3)}),
    ("4 = 1 = 3, 3 < 2", 3, {(1, 2)}),
])
def test_integer_equality_merges_the_numbers(text, n, relations):
    c = pc.causet(text)
    assert c.n == n
    assert _relations(c) == relations
    assert len(set(c.labels.tolist())) == n


def test_le_is_read_as_lt_with_a_warning_and_lt_alone_is_quiet():
    with pytest.warns(pc.PyCausetWarning, match=r"strict relation \(x < y\) everywhere, so <= was read"):
        a = pc.causet("a <= b, b <= b")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = pc.causet("a < b, b = b")
    assert a.labels.tolist() == b.labels.tolist() and _relations(a) == _relations(b)


def test_an_element_with_no_relations():
    c = pc.causet("a < b, c = c")
    assert c.n == 3 and _relations(c) == {("a", "b")}


@pytest.mark.parametrize("text", ["a < a", "a < b, b = a", "a > b = a"])
def test_an_element_before_itself_raises(text):
    with pytest.raises(ValueError, match="precedes itself"):
        pc.causet(text)


def test_a_string_without_a_relation_is_not_a_poset_string():
    for text in ("", "a", "10"):
        with pytest.raises(TypeError, match="not str"):
            pc.causet(text)


@pytest.mark.parametrize("text", ["a<b,", "a<b,,c<d", "a<b, c", "a<", "<a", "a<<b", "a<b c"])
def test_a_claim_that_is_not_a_relation_raises(text):
    if text == "a<b c":  # spaces are invisible: "bc" is one name
        assert pc.causet(text).labels.tolist() == ["a", "bc"]
        return
    with pytest.raises(ValueError, match="poset string"):
        pc.causet(text)


def test_a_cycle_raises_and_names_it():
    with pytest.raises(ValueError, match=r"cycle \((a|b|c) < (a|b|c) < (a|b|c) < (a|b|c)\)"):
        pc.causet("a < b, b < c, c < a")
    with pytest.raises(ValueError, match=r"cycle \(\d < \d"):
        pc.causet("1 < 2, 2 < 1")


def test_a_poset_string_comes_alone():
    with pytest.raises(ValueError, match="alone"):
        pc.causet("a < b", labels=["x", "y"])


def test_names_survive_restrict_and_save(tmp_path):
    c = pc.causet("a < b < c, a < d")
    sub = c.restrict([0, 2])
    assert sub.labels.tolist() == ["a", "c"]
    path = tmp_path / "p.pycauset"
    pc.save(c, path)
    back = pc.load(path)
    assert back.labels.tolist() == c.labels.tolist()
    assert _relations(back) == _relations(c)


def test_string_labels_with_a_matrix():
    c = pc.causet([[0, 1], [0, 0]], labels=["early", "late"])
    assert c.labels.tolist() == ["early", "late"]
    with pytest.raises(ValueError, match="distinct"):
        pc.causet([[0, 1], [0, 0]], labels=["x", "x"])


def test_a_poset_string_set_has_no_embedding():
    c = pc.causet("a < b")
    assert repr(c) == "<CausalSet n=2>"
    with pytest.raises(ValueError):
        c.coordinates()
