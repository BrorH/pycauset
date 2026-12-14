---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.causet

```python
pycauset.causet(n=None, *, density=None, spacetime=None, seed=None, matrix=None, validate=True, labels=None)
```

A causal set: sprinkled into a spacetime region, or built from a causal matrix.

The same as `pycauset.CausalSet(...)`. Sprinkling places `n` points (or a Poisson number at
`density`) uniformly in the region and relates them by the causal order. `pc.causet(C)` builds
the set from a causal matrix `C` instead (the same as `matrix=C`).

## Parameters

* **n** (*int, causal matrix or None*): The number of elements (exactly n), or a causal matrix (see `matrix`).
* **density** (*float or None*): The mean number of elements per unit volume (a Poisson number), instead of `n`.
* **spacetime** (*MinkowskiDiamond or None*): The region; the 2-D causal diamond by default. With `matrix` and no `seed` it is only recorded (`c.spacetime`, and the dimension `pauli_jordan` takes by default): the set has no coordinates.
* **seed** (*int, str or None*): The sprinkling's seed: an integer in [0, 2**64) (NumPy integers too) or a string (hashed). With `matrix`, only together with the `spacetime` the matrix was sprinkled into.
* **matrix** (*causal matrix or None*): Build the set from this causal matrix instead (no coordinates): a square PyCauset matrix or 2-D array (NumPy, nested lists) of 0 and 1, 1 where element i precedes element j. It must be naturally labelled: relations above the diagonal only (`natural_labelling` relabels one that is not). PyCauset uses the strict relation (x < y): set diagonal entries (the reflexive x <= x) are dropped with a `PyCausetWarning`. Its size is the set's; `density` does not apply.
* **validate** (*bool*): With `matrix`: check that it is a strict partial order (reflexive-free, antisymmetric, transitive; O(n^3) bit operations), or with `spacetime` and `seed` that it is their sprinkle (the coordinates are regenerated from them; O(n^2)). False trusts it: on a matrix that is not an order the results are not defined (`longest_chain` and `layers` assume transitivity and can return a chain `is_chain` rejects; `links` raises ValueError), and on one that is not the sprinkle `coordinates()` contradicts it.
* **labels** (*sequence of int or None*): With `matrix`: the elements' labels by index (n distinct integers), kept as `c.labels`; for example the labels `natural_labelling` returns. `range(n)` by default.

## Returns

* **CausalSet**: The causal set.

## Raises

* **TypeError**: `n`, `density`, `seed` or `spacetime` of another type; `matrix` not 2-D data.
* **ValueError**: Neither `n` nor `density`, a negative `n`, `n` and `density` together, a density not positive and finite, a seed out of range, `density` or a lone `seed` with `matrix`, an `n` other than the matrix's size, a `matrix` that is not square or has values other than 0 / 1, relations below the diagonal, or one that is not a partial order (transitive: every relation of a relation's relation), or one given with a `spacetime` and `seed` it is not the sprinkle of.
* **MemoryError**: A sprinkle too large for the machine (the message gives the bytes it needs).

## Examples

```python
import pycauset as pc

c = pc.causet(n=1000, seed=42)
assert len(c) == 1000

# From a causal matrix: 0 < 1 < 2 and 0 < 3 (the strict relation: a zero diagonal)
d = pc.causet([ [0, 1, 1, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0] ])
assert pc.sum(d.C) == 4
```

## See also

* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: a bit-packed strictly upper triangular matrix
* [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: the Pauli-Jordan matrix of a causal set
* [[docs/functions/pycauset.plot.md|pycauset.plot]]: a causal set's Hasse diagram
* [[docs/functions/pycauset.save.md|pycauset.save]]: write a .pycauset file
* [[guides/Causal Sets.md|Causal Sets]]
