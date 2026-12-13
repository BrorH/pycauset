---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.sprinkle

```python
pycauset.sprinkle(spacetime, n=None, *, density=None, seed=None)
```

A causal set sprinkled into a spacetime region: `n` points (or a Poisson number at
`density`) placed uniformly at random and related by the region's causal order.

The same as `spacetime.sprinkle(n, ...)`. The set stores its points; its causal matrix is
computed from them when it is first needed (`c.C`), so a sprinkle of a million elements
takes megabytes, not the 62 GB of its causal matrix.

## Parameters

* **spacetime** (*MinkowskiDiamond*): The region.
* **n** (*int or None*): The number of elements (exactly n).
* **density** (*float or None*): The mean number of elements per unit volume (a Poisson number), instead of `n`.
* **seed** (*int, str or None*): The seed: an integer in [0, 2**64) or a string (hashed); None draws one. The same seed and region give the same set.

## Returns

* **CausalSet**: The sprinkled set, naturally labelled (by time).

## Raises

* **TypeError**: `spacetime` not a region, or `n`, `density` or `seed` of another type.
* **ValueError**: Neither `n` nor `density`, or both; a negative `n`; a density not positive and finite.
* **MemoryError**: Points too many for the machine.

## Examples

```python
import pycauset as pc

st = pc.spacetime.MinkowskiDiamond(4)
c = pc.sprinkle(st, 1000, seed=1)
assert len(c) == 1000 and c.coordinates().shape == (1000, 4)
```

## See also

* [[docs/functions/pycauset.causet.md|pycauset.causet]]: a causal set from a causal matrix
* [[docs/functions/pycauset.spacetime.MinkowskiDiamond.sprinkle.md|pycauset.spacetime.MinkowskiDiamond.sprinkle]]: the same, as the region's method
* [[guides/Causal Sets.md|Causal Sets]]
