"""Class questions (core/ClassQuestions.hpp) answer from an object's tag, (structure, dtype) and
whether it is a view over a causal matrix's bits, not from RTTI. These tests hold the tags to
RTTI's answer for every class the catalogue offers, its views and the bit views."""

import pycauset as pc

import numpy as np
import pytest

from tests.atlas.atlas import DTYPES, STRUCTURES, VIEWS, Unavailable, build, reference
from tests.conftest import requires_lazy

native = pc._native


def _objects():
    for structure in STRUCTURES:
        for dtype in DTYPES:
            try:
                x = build(structure, dtype, reference(structure, dtype, 3), 3)
            except (Unavailable, TypeError, ValueError):
                continue
            yield f"{structure}-{dtype}", x


@pytest.mark.parametrize("view", sorted(VIEWS))
def test_tags_name_the_class_rtti_finds(view):
    fn = VIEWS[view][0]
    asked = 0
    for name, x in _objects():
        try:
            y = fn(x)
        except (TypeError, ValueError, IndexError):
            continue
        if not isinstance(y, (native.MatrixBase, native.VectorBase)):
            continue
        assert native._class_tags_agree(y), f"{name} viewed {view}: {type(y).__name__}"
        asked += 1
    assert asked > 0


@requires_lazy
def test_bit_views_are_asked_by_their_tag():
    rng = np.random.default_rng(5)
    c = pc.causal_matrix(np.triu(rng.integers(0, 2, (12, 12)), 1).astype(bool))
    views = [c + c.T, c - c.T, 2 * c, 0.5 * c, 300 * c, 70000 * c, c + pc.IdentityMatrix(12), 0.5 * (c - c.T),
             1j * (c - c.T), (c + c.T).T, (2 * c).T]
    for v in views:
        assert native._debug_is_closure(v), type(v).__name__
        assert native._class_tags_agree(v)
    w = c + c.T
    w[0, 1] = 5  # a write materializes the closure in place: still the same class
    assert native._class_tags_agree(w)
