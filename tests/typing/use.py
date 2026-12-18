# Type-checked by tests/engine/test_typing.py (mypy, against python/pycauset/__init__.pyi only).
from typing import reveal_type

import pycauset as pc

import numpy as np

A = pc.matrix(np.ones((2, 2)))
reveal_type(A)  # R: pycauset.MatrixBase
reveal_type(A.is_transposed())  # R: bool
reveal_type(pc.int8)  # R: str
reveal_type(pc.inv(A))  # R: Any
T = pc.causal_matrix(4)
reveal_type(T)  # R: pycauset.TriangularMatrix
reveal_type(T.shape)  # R: tuple[Any, ...]
reveal_type(pc.CausalSet([[0, 1], [0, 0]]).n)  # R: int
reveal_type(len(pc.CausalSet([[0, 1], [0, 0]])))  # R: int
