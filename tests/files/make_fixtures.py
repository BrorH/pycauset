"""Write the golden files of one file-format revision: tests/files/format<N>/, each object saved
with `pc.save` beside `expected.npz` (its values as NumPy arrays) and `expected.json` (class,
dtype, info). Run once per revision with the build that introduces it; the files are then never
rewritten: every later build must load them (tests/engine/test_file_fixtures.py).

    PYTHONPATH=python python tests/files/make_fixtures.py
"""
import json
import sys
from pathlib import Path

import pycauset as pc
from pycauset._internal.container import _FORMAT_VERSION

import numpy as np


def objects():
    rng = np.random.default_rng(20261218)
    a = rng.standard_normal((3, 4))
    s = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    st = pc.spacetime.MinkowskiDiamond(2)
    c = pc.causet(np.asarray(st.sprinkle(20, seed=2).C))  # held as its bits
    pts = st.sprinkle(30, seed=5)
    blk = pc.matrix(((pc.matrix(np.eye(2)), pc.matrix(np.ones((2, 3)))),
                     (pc.matrix(np.zeros((1, 2))), pc.matrix(np.arange(3.0).reshape(1, 3)))))
    return {
        "dense_float64": pc.matrix(a),
        "dense_float64_T_scaled": pc.matrix(a).T * 2.5,
        "bool_dense": pc.matrix(rng.random((5, 7)) < 0.5),
        "causal_bits": c.C,
        "bit_view_pauli_jordan": c.pauli_jordan(),  # a lazy view: its bits and the view
        "triangular_float32": pc.matrix(np.triu(a[:3, :3]).astype(np.float32)).astype("float32"),
        "hermitian_complex128": pc.matrix(s + s.conj().T),
        "diagonal_int32": pc.diag(np.array([1, -2, 3], dtype=np.int32)),
        "identity_complex": (1 - 2j) * pc.identity(3, dtype="complex128"),
        "vector_int64": pc.vector(np.array([5, -6, 7], dtype=np.int64)),
        "vector_float16": pc.vector(np.array([0.5, -1.25, 3.0], dtype=np.float16)),
        "block_matrix": blk,
        "causet_matrix": c,
        "causet_points": pts,
    }


def expected(o):
    if isinstance(o, pc.CausalSet):
        out = {"C": np.asarray(o.C)}
        if o._points is not None:
            out["coordinates"] = np.asarray(o.coordinates())
        return out
    return {"values": np.asarray(o)}


def main() -> int:
    d = Path(__file__).parent / f"format{_FORMAT_VERSION}"
    if d.exists() and any(d.iterdir()):
        print(f"{d} exists: golden files are never rewritten", file=sys.stderr)
        return 1
    d.mkdir(parents=True, exist_ok=True)
    arrays, meta = {}, {}
    for name, o in objects().items():
        pc.save(o, d / f"{name}.pycauset", attrs={"fixture": name, "n": 3, "ratio": 0.5, "z": 1j})
        for k, v in expected(o).items():
            arrays[f"{name}/{k}"] = v
        meta[name] = {"class": type(o).__name__, "dtype": None if isinstance(o, pc.CausalSet) else str(o.dtype),
                      "info": {k: v for k, v in pc.info(d / f"{name}.pycauset").items()
                               if k in ("kind", "shape", "dtype", "structure")}}
    np.savez(d / "expected.npz", **arrays)
    (d / "expected.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(meta)} files to {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
