"""Every kind of matrix and vector survives save / load, pickle and deepcopy with its class,
dtype and values (review session 10): structures, views (factors, transposes, conjugation,
windows), the lazy views over causal bits (cast views, shifts, closures) and every dtype family.
A pickling round trip of each kind found F-145 (a lower triangle pickled as zeros) and a
complex_float16 that came back complex_float32."""

from __future__ import annotations

import copy
import pickle

import pycauset as pc

import numpy as np
import pytest

B = np.triu(np.arange(1, 50).reshape(7, 7) % 5 + 1).astype(float)


def _objects():
    c = pc.causal_matrix(7, seed=2)
    i = pc.IdentityMatrix(7)
    tri = pc._native._pack_as(pc.matrix(B), "triangular", True)
    return {
        "causal": c, "causal.T": c.T, "2C": 2 * c, "0.5C.T": (0.5 * c).T, "I-C": i - c, "(I-C)/3": (i - c) / 3,
        "C-C.T": c - c.T, "0.5(C-C.T)": 0.5 * (c - c.T), "K-K.T": (lambda k: k - k.T)(0.5 * c),
        "C[1:5,1:5]": c[1:5, 1:5], "triangular": tri, "triangular.T*2": tri.T * 2,
        "symmetric*1j": pc._native._pack_as(pc.matrix(B + B.T), "symmetric") * 1j,
        "antisymmetric.T": pc._native._pack_as(pc.matrix(B - B.T), "antisymmetric").T,
        "hermitian.T": pc.hermitian(np.array([[1.0, 1j], [-1j, 2.0]])).T,
        "diagonal int*3": pc.diag(pc.diagonal(pc.matrix(B, dtype="int32"))) * 3, "2.5*I": 2.5 * i,
        "I(2,3)*2": pc.IdentityMatrix(2, 3) * 2, "dense window": pc.matrix(B)[1:4, 2:6],
        "dense.T.conj": pc.matrix(B + 1j).T.conj(), "float16*0.5": pc.matrix(B, dtype="float16") * 0.5,
        "complex_float16": pc.matrix(B + 1j, dtype="complex_float16"), "uint8*3": pc.matrix(B, dtype="uint8") * 3,
        "vector*2": pc.vector(np.arange(5)) * 2, "vector.T": pc.vector(np.arange(5.0)).T,
        "unit vector*3": pc.UnitVector(5, 2) * 3,
        "complex_float16 vector": pc.vector(np.arange(3.0) - 1j, dtype="complex_float16"),
    }


OBJECTS = _objects()


def _check(original, copied):
    assert type(copied) is type(original) and copied.dtype == original.dtype
    want, got = pc.to_numpy(original, allow_huge=True), pc.to_numpy(copied, allow_huge=True)
    assert got.shape == want.shape and np.array_equal(got, want)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", list(OBJECTS))
def test_save_load(name, tmp_path):
    o = _objects()[name]
    p = tmp_path / "x.pycauset"
    pc.save(o, p)
    _check(o, pc.load(p))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", list(OBJECTS))
@pytest.mark.parametrize("how", ["pickle", "deepcopy", "copy"])
def test_pickle_and_copy(name, how):
    o = _objects()[name]
    f = {"pickle": lambda x: pickle.loads(pickle.dumps(x)), "deepcopy": copy.deepcopy, "copy": copy.copy}[how]
    _check(o, f(o))
