---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.matmul

```python
pycauset.matmul(a, b)
```

The matrix product `a @ b` (NumPy's `matmul`), the engine choosing the kernel by structure and dtype.

Shapes as NumPy: `(m, k) @ (k, n)` is `(m, n)`, a matrix times a vector `(m, k) @ (k,)` is
`(m,)`, `(k,) @ (k, n)` is `(n,)` (a transposed `(1, k)` vector gives the `(1, n)` row), two
vectors their dot product. A transposed vector is PyCauset's own (not NumPy's): `v @ w.T`
is the outer product and `v.T @ w` the scalar inner product, and a 1-D NumPy array beside
one is a vector too (`ndarray(k,) @ v.T` is the `(k, n)` outer product, NumPy's `(1,) @ (1, n)`
rule does not apply). A `BlockMatrix` operand gives a block matrix, block by block.

## Parameters

* **a** (*matrix, vector or BlockMatrix*): The left operand.
* **b** (*matrix, vector or BlockMatrix*): The right operand (`a`'s columns = `b`'s rows).

## Returns

* **matrix, vector or scalar**: By the operands' ranks.

## Raises

* **ValueError**: The inner dimensions differ.
* **OverflowError**: An integer entry does not fit the 64-bit dtype: int64 for signed and bool operands (from 2^63), uint64 for unsigned ones.

## Notes

The values are NumPy's; the result keeps a structure when the product has it:

| Operands | Result |
|---|---|
| identity `@` X, X `@` identity | X scaled (X's structure) |
| upper triangular `@` upper triangular | `TriangularMatrix` (a diagonal only if both have one) |
| causal `@` causal (strict bool triangles) | `TriangularMatrix` of path counts, int8 / int16 / int32 by n |
| diagonal `@` diagonal | `DiagonalMatrix` |
| diagonal `@` triangular, triangular `@` diagonal | `TriangularMatrix` of the triangle's orientation |
| anything else (a lower triangle `T.T` included) | dense |

Structured products skip structural zeros, so they differ from NumPy only where a skipped
`0 * inf` or `0 * nan` would give nan. Integer products are exact: the dtype widens when an
entry could leave NumPy's (judged from the operands' value ranges); past 64 bits an entry that
does not fit raises `OverflowError` (DType System §5.1).

A float or complex dense product of at least 16 x 16 and 65,536 elements, and the causal path
count, is lazy: it is computed when first read, and `(A @ B) @ x`, `sum`, `trace` of it are
computed from `A` and `B` (Lazy Evaluation guide).

## Examples

```python
import pycauset as pc

A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
print(pc.matmul(A, A))           # the same as A @ A
# [ [ 7. 10.]
#   [15. 22.]]
C = pc.causal_matrix([ [0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0] ])
P = C @ C                        # P[i, j]: the number of chains i < k < j
print(P)
# [ [0 0 1 2]
#   [0 0 0 1]
#   [0 0 0 0]
#   [0 0 0 0]]
# the smallest integer dtype that holds the counts
print(P.dtype)  # int8
```

## See also

* [[docs/functions/pycauset.dot.md|pycauset.dot]]: NumPy's dot
* [[docs/functions/pycauset.vecdot.md|pycauset.vecdot]]: the conjugate dot product of two vectors
* [[docs/functions/pycauset.outer.md|pycauset.outer]]: the outer product of two vectors
* [[docs/functions/pycauset.matrix_power.md|pycauset.matrix_power]]: an integer power by repeated squaring
* [[docs/functions/pycauset.multiply.md|pycauset.multiply]]: the element-wise product
* [[docs/functions/pycauset.materialize.md|pycauset.materialize]]: compute a lazy result and store it
* [[guides/Lazy Evaluation.md|Lazy Evaluation]]
