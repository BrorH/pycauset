# Sprinkle a causal set and count its relations

**Task:** place points at random in a region of Minkowski spacetime, read off their causal order,
and count relations, links and paths, up to the Myrheim-Meyer estimate of the dimension.

## Sprinkle

```python
import numpy as np
import pycauset as pc

c = pc.causet(n=2000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=42)
print(repr(c))   # <CausalSet n=2000 spacetime=MinkowskiDiamond(dimension=4) seed=42>
print(len(c), round(c.density, 1))   # 2000 15278.9
```

`n=` places exactly n points; `density=` draws a Poisson number with that mean per unit volume
instead, as the physics asks for:

```python
d = pc.causet(density=500.0, seed=1)   # the 2D diamond has volume 1/2
print(d.n)                             # 250 (a Poisson draw: other seeds give 238, 224, ...)
```

The seed makes the set reproducible: the same `(n, spacetime, seed)` gives the same set again
(a saved set regenerates its coordinates this way). Leave it out and a random one is drawn and recorded in `c.seed`.

## Count

The causal matrix `c.C` has a 1 at `(i, j)` when element i precedes element j. Elements are
numbered by time, so it is strictly upper triangular, and it is stored as bits:

```python
C = c.C
print(type(C).__name__, C.dtype)   # TriangularMatrix bool

print(pc.sum(C))                   # 205314   relations (related pairs)
print(round(c.relation_fraction(), 4))        # 0.1027   of the n(n-1)/2 pairs
print(round(c.myrheim_meyer_dimension(), 2))  # 3.97     a 4D sprinkle

L = c.links()                      # the links: relations with nothing in between
print(L.sum())                     # 55068

print(C.sum(axis=1)[:5])           # [1407 1339 1245 1192 1210]   size of each element's future
print(C.sum(axis=0)[-3:])          # [1230 1279 1354]             size of each element's past
print(pc.sum(C @ C))               # 4286832  chains of three elements
```

`C @ C` counts paths of length two (its `(i, j)` entry is the number of elements between i and
j), so its sum counts the 3-element chains. It is computed on the packed bits into the smallest
integer type that holds the counts.

## Why

The sprinkle, the relation count, the links and the path counts all run on the bit-packed matrix
in C++, on every core. Against the best NumPy route on a 10-core Windows PC (BENCHMARKS.md,
"Causal-set workloads", n = 20,000): sprinkling is 341x faster, links 528x, `C @ C` 37x, the
relation count 24x. In this page's terms: the 4D sprinkle of 50,000 elements (156 MB of bits,
where NumPy's bool array would be 2.5 GB) took 0.25 s (a run on a 10-core Windows PC) and its Myrheim-Meyer
dimension (4.002) 0.01 s.

The Myrheim-Meyer estimate inverts the expected relation fraction of a sprinkle into a d-dimensional
diamond, `f(d) = Gamma(d+1) Gamma(d/2) / (2 Gamma(3d/2))`. Its statistical error falls like
1/sqrt(n) (a standard deviation of 0.24 at n = 100 in 4D), with a small positive bias at small n.

## See also

- [[docs/functions/pycauset.causet.md|pycauset.causet]],
  [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]],
  [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]
- [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]],
  [[docs/functions/pycauset.sum.md|pycauset.sum]]
- [[guides/howto/Intervals Chains and Layers|Compute intervals, chains and layers]]
- [[guides/Causal Sets|Causal Sets]]
- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]
