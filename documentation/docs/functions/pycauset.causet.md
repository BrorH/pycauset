---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.causet

```python
pycauset.causet(n=None, *, density=None, spacetime=None, seed=None, matrix=None, validate=True)
```

A causal set: sprinkled into a spacetime region, or built from a causal matrix.

The same as `pycauset.CausalSet(...)`. Sprinkling places `n` points (or a Poisson number at
`density`) uniformly in the region and relates them by the causal order.

## Parameters

* **n** (*int or None*): The number of elements (exactly n).
* **density** (*float or None*): The mean number of elements per unit volume (a Poisson number), instead of `n`.
* **spacetime** (*MinkowskiDiamond or None*): The region; the 2-D causal diamond by default.
* **seed** (*int, str or None*): The sprinkling's seed: an integer in [0, 2**64) (NumPy integers too) or a string (hashed). With `matrix`, only together with the `spacetime` the matrix was sprinkled into.
* **matrix** (*causal matrix or None*): Build the set from this causal matrix instead (no coordinates): a PyCauset matrix of dtype bool, `pc.causal_matrix(data)` makes one. Its size is the set's; `density` does not apply.
* **validate** (*bool*): With `matrix`: check that it is a strict partial order (reflexive-free, antisymmetric, transitive; O(n^3) bit operations), or with `spacetime` and `seed` that it is their sprinkle (the coordinates are regenerated from them; O(n^2)). False trusts it: on a matrix that is not an order the results are not defined (`longest_chain` and `layers` assume transitivity and can return a chain `is_chain` rejects; `links` raises ValueError), and on one that is not the sprinkle `coordinates()` contradicts it.

## Returns

* **CausalSet**: The causal set.

## Raises

* **TypeError**: `n`, `density`, `seed` or `spacetime` of another type; `matrix` not a PyCauset matrix of dtype bool.
* **ValueError**: A negative `n`, `n` and `density` together, a density not positive and finite, a seed out of range, `density` or a lone `seed` with `matrix`, a `matrix` that is not a strict partial order, or one given with a `spacetime` and `seed` it is not the sprinkle of.
* **MemoryError**: A sprinkle too large for the machine (the message gives the bytes it needs).

## Examples

```python
import pycauset as pc

c = pc.causet(n=1000, seed=42)
assert len(c) == 1000
```

## See also

* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: the matrix alone
