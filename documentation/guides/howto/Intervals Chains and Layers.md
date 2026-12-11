# Compute intervals, chains and layers

**Task:** the order-theoretic quantities of a causal set: an element's past and future, the
interval (causal diamond) between two elements, a longest chain, and the layering by rank.

```python
import numpy as np
import pycauset as pc

c = pc.causet(n=1000, seed=7)        # 2D diamond
```

## Past, future and intervals

```python
print(c.C[10, 900])                  # True: element 10 precedes element 900
print(len(c.past(500)), len(c.future(500)))   # 234 260

I = c.interval(0, 999)               # the elements strictly between 0 and 999
print(len(I), I[:5])                 # 952 [1 2 3 4 5]
print((c.C @ c.C)[0, 999])           # 952: the same count, as a path count
```

An interval is a causal set of its own. Index the causal matrix with it and build a set from the
result:

```python
sub = pc.causet(c.C[I][:, I])
print(repr(sub))                                 # <CausalSet n=952>
print(round(sub.myrheim_meyer_dimension(), 3))   # 1.989
```

`I` is sorted, so the sub-order keeps the time labelling that `causet` requires.

## Chains and antichains

```python
chain = c.longest_chain()
print(len(chain), chain[:6])         # 57 [ 0  2  3  5 10 19]
print(c.is_chain(chain))             # True
```

The length of a longest chain is the height of the order. In a sprinkle into a d-dimensional
diamond it grows like n^(1/d) and gives a second estimate of the dimension and a measure of
proper time between the endpoints.

## Layers

`layers()[k]` holds the elements whose longest chain from the past ends at them with k + 1
elements. Each layer is an antichain, and there are as many layers as the height:

```python
layers = c.layers()
print(len(layers), [len(l) for l in layers[:5]])   # 57 [5, 9, 12, 20, 9]
print(c.is_antichain(layers[0]))                    # True: the minimal elements

small = pc.causet(n=12, seed=1)
print(small.layers())
# [array([0, 1, 4]), array([2, 3, 5]), array([6, 7, 8]), array([9]), array([10]), array([11])]
```

## Why

Every one of these reads the bit-packed causal matrix directly: `past` and `future` read one
column or row, the interval intersects them, and `longest_chain` and `layers` walk the matrix once
by blocks of rows, on every core. They work unchanged on a matrix in a file (BENCHMARKS.md, "Bigger
than RAM": the longest chain of a 10^6-element 4D sprinkle, height 69, in 29 s from a 58.2 GiB
file on a 10-core Windows PC). Their results are index arrays of O(n) size, NumPy arrays, ready for
plotting or for indexing back into `c.C`.

## See also

- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]] (`past`, `future`,
  `interval`, `longest_chain`, `layers`, `is_chain`, `is_antichain`)
- [[guides/howto/Sprinkle a Causal Set|Sprinkle a causal set and count its relations]]
- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]
- [[guides/Visualization|Visualization]] (the Hasse diagram drawn by layers)
