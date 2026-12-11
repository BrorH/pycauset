# Matrices

PyCauset has one class per **storage structure**. The element type is an attribute,
`A.dtype`, as in NumPy; every structure supports the dtypes listed on its page.

| class | stores | dtypes |
|---|---|---|
| [[docs/classes/matrix/pycauset.DenseMatrix.md|DenseMatrix]] | all `rows × cols` elements | all 15 |
| [[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]] | the upper triangle (causal matrices: dtype `bool`) | all 15 |
| [[docs/classes/matrix/pycauset.SymmetricMatrix.md|SymmetricMatrix]] | the upper triangle, `A == A.T` | all 15 |
| [[docs/classes/matrix/pycauset.AntiSymmetricMatrix.md|AntiSymmetricMatrix]] | the upper triangle (the diagonal stored as zeros), `A == -A.T` | signed: integers, floats, complex |
| [[docs/classes/matrix/pycauset.HermitianMatrix.md|HermitianMatrix]] | the upper triangle, `A == A.conj().T` | complex dtypes |
| [[docs/classes/matrix/pycauset.SkewHermitianMatrix.md|SkewHermitianMatrix]] | the upper triangle, `A == -A.conj().T` | complex dtypes |
| [[docs/classes/matrix/pycauset.DiagonalMatrix.md|DiagonalMatrix]] | the diagonal | all 15 |
| [[docs/classes/matrix/pycauset.IdentityMatrix.md|IdentityMatrix]] | nothing (read-only) | all 15 |
| [[docs/classes/matrix/pycauset.BlockMatrix.md|BlockMatrix]] | a grid of other matrices (experimental) | the promotion of its blocks |

A complex `SymmetricMatrix` (`A == A.T`) and a `HermitianMatrix` (`A == A.conj().T`) are
different structures. `complex_float16` stores interleaved float16 pairs (4 bytes per element)
in every structure.
A combination that does not exist raises `ValueError` saying why.

All of them share the methods of [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]].
Construct matrices with [[docs/functions/pycauset.matrix.md|pycauset.matrix]],
[[docs/functions/pycauset.zeros.md|zeros]], [[docs/functions/pycauset.causal_matrix.md|causal_matrix]]
or the class constructors.

## dtypes

| dtype | element | bytes per element |
|---|---|---|
| `bool` | bit (0/1) | 1/8 (`DenseMatrix`, `TriangularMatrix`, vectors); 1 in a `SymmetricMatrix` or `DiagonalMatrix` |
| `int8`, `int16`, `int32`, `int64` | signed integer | 1, 2, 4, 8 |
| `uint8`, `uint16`, `uint32`, `uint64` | unsigned integer | 1, 2, 4, 8 |
| `float16`, `float32`, `float64` | IEEE float | 2, 4, 8 |
| `complex_float16`, `complex_float32`, `complex_float64` | complex | 4, 8, 16 |

NumPy has no `complex_float16`; it exports as `complex64`.

The tokens `pc.bool`, `pc.int8`, ..., `pc.complex_float64` (and the aliases `pc.bool_`, `pc.bit`,
`pc.int_`, `pc.complex64`, `pc.complex128`) name these dtypes; a string or a NumPy dtype works
the same.

## Example

```python
import pycauset as pc

for X in (pc.zeros((3, 3)), pc.symmetric([ [1, 2], [2, 1] ]), pc.diag([1.0, 2.0]),
          pc.identity(3), pc.causal_matrix(4, seed=1)):
    print(type(X).__name__, X.dtype)
# DenseMatrix float64
# SymmetricMatrix int32
# DiagonalMatrix float64
# IdentityMatrix float64
# TriangularMatrix bool
```

## See also

* [[docs/index.md|API Reference]]: the functions that build and use these classes
* [[guides/Matrix Guide.md|Matrix Guide]]: what each class stores and how to choose
* [[guides/Storage and Memory.md|Storage and Memory]]: RAM and file-backed storage
* [[internals/DType System.md|DType System]]: how result dtypes are chosen
