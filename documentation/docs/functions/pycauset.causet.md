<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.causet

```python
pycauset.causet(n=None, *, density=None, spacetime=None, seed=None, matrix=None)
```

A causal set: sprinkled into a spacetime region, or built from a causal matrix.

The same as `pycauset.CausalSet(...)`. Sprinkling places `n` points (or a Poisson number at
`density`) uniformly in the region and relates them by the causal order.

## Parameters

* **n** (*int or None*): The number of elements (exactly n).
* **density** (*float or None*): The mean number of elements per unit volume (a Poisson number), instead of `n`.
* **spacetime** (*MinkowskiDiamond or None*): The region; the 2-D causal diamond by default.
* **seed** (*int, str or None*): The sprinkling's seed (a string is hashed).
* **matrix** (*causal matrix or None*): Build the set from this causal matrix instead (no coordinates).

## Returns

* **CausalSet**: The causal set.

## Examples

```python
import pycauset as pc

c = pc.causet(n=1000, seed=42)
assert len(c) == 1000
```

## See also

* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: the matrix alone
