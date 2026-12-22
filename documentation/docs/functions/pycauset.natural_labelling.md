---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.natural_labelling

```python
pycauset.natural_labelling(matrix)
```

A causal matrix in natural labelling, and the labels that take it there.

A causal set's elements are labelled so that `i < j` whenever element `i` precedes element
`j` (natural labelling): its causal matrix has relations above the diagonal only. This
relabels any order to that form, for `pc.causet`, which takes naturally labelled matrices.

## Parameters

* **matrix** (*square matrix or 2-D array of 0 / 1*): An order in any labelling: 1 where element i precedes element j, as `pc.causet` takes it (a PyCauset matrix, a NumPy array, nested lists). Set diagonal entries are dropped with a `PyCausetWarning` (the strict relation).

## Returns

* **(TriangularMatrix, numpy.ndarray)**: `C`, the causal matrix relabelled (a strictly upper triangular bool matrix), and `labels`, int64: `labels[k]` is the index in `matrix` of the element at index `k` of `C`, so `C[a, b] == matrix[labels[a], labels[b]]`. Among the elements free to come next the one with the smallest index comes first: a matrix already in natural labelling comes back unchanged, with `labels = 0 .. n - 1`.

## Raises

* **ValueError**: The relation has a cycle (the message names it): it is not an order, and no labelling is natural. Transitivity is not checked here; `pc.causet` checks it.

## Notes

O(n^2 / 64 + r) for r relations: one pass over the matrix's bits to count each element's
predecessors, then a topological sort (Kahn's algorithm) and one pass to write the result.

## Examples

```python
import numpy as np
import pycauset as pc

# 2 < 0 < 1: element 2 comes first
M = np.array([ [0, 1, 0],
               [0, 0, 0],
               [1, 1, 0] ])
C, labels = pc.natural_labelling(M)
assert labels.tolist() == [2, 0, 1]
c = pc.causet(C, labels=labels)
assert c.future(0).tolist() == [1, 2] and c.labels.tolist() == [2, 0, 1]
```

## See also

* [[docs/functions/pycauset.causet.md|pycauset.causet]]: a causal set from a naturally labelled matrix
* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: a bit-packed strictly upper triangular matrix
* [[guides/Causal Sets.md|Causal Sets]]
