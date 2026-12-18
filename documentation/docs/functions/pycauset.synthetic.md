# pycauset.synthetic

Synthetic poset generators ("a causet is just a poset"). Each builds a valid causal order
directly (no continuum geometry) and returns a `CausalSet` that passes `validate()`.

```python
from pycauset import synthetic

c = synthetic.chain(5)                       # the total order
print(repr(c), c.relation_fraction())        # <CausalSet n=5> 1.0
print(synthetic.antichain(5).relation_fraction())   # 0.0: the empty order
t = synthetic.transitive_percolation(0.3, 200, seed=1)
print(repr(t), len(t.longest_chain()))       # <CausalSet n=200 seed=1> 81
g = synthetic.product_order((2, 3))          # a 2 x 3 grid poset
print(g.C)
# [ [0 1 1 1 1 1]
#   [0 0 1 0 1 1]
#   [0 0 0 0 0 1]
#   [0 0 0 0 1 1]
#   [0 0 0 0 0 1]
#   [0 0 0 0 0 0]]
p = synthetic.poset([(0, 1), (1, 2)])        # 0 < 1 < 2, closed: 0 < 2 too
print(p.C[0, 2])                             # True
```

## Generators

| function | description |
| :-- | :-- |
| `chain(n)` | The total order `0 < 1 < … < n-1`. |
| `antichain(n)` | The empty order (no relations). |
| `transitive_percolation(p, n, seed=None)` | Random causet from bond percolation on a total order: every pair `i < j` related with probability `p`, independently, then transitively closed. |
| `random_dag_order(p, n, seed=None)` | Another name for `transitive_percolation` (the same model, also called the random graph order): the same arguments give the same set. |
| `product_order(dims)` | The grid poset (product of chains): an element per grid point, labelled in row-major order, `a < b` when every coordinate of `a` is at most that of `b`. `product_order(())` is the one-element set. Its spectra have exactly repeated eigenvalues: the top-k eigen functions (`k=`) can return them fewer times than they occur; use the full `eigh` / `eigvalsh`. |
| `poset(relations, n=None)` | An explicit user order from `(i, j)` pairs ("i precedes j"), transitively closed. Every pair needs `i < j` (label the elements in an order compatible with the relations); a pair with `i >= j` or an index outside `0 .. n - 1` raises `ValueError`, an index that is not an integer (a bool included) `TypeError`. |

Each generator applies the transitive closure internally and returns a validated `CausalSet`.

## Arguments

- Sizes (`n`, the entries of `dims`) are non-negative integers: a negative one raises
  `ValueError`, a float or a bool `TypeError`.
- `p` is a probability: outside `[0, 1]` or nan raises `ValueError`, a non-number `TypeError`.
- `seed` is taken as by [[docs/functions/pycauset.causet.md|pycauset.causet]]: an integer
  (`0 .. 2**64 - 1`, Python's or NumPy's), a string (hashed) or `None` (a fresh one, drawn from
  Python's `random`). The set keeps the integer as `c.seed`, so
  `transitive_percolation(p, n, seed=c.seed)` makes it again.

## Cost

The engine builds each order as its bits (`n² / 16` bytes: 6 MB at `n = 10,000`, 625 MB at
`n = 100,000`), adding the relations that follow from the direct ones in one pass from the last
element back: element `i`'s relations are its direct successors and theirs, taking only the
successors not already reached (about `links x n / 64` word operations). No dense `n x n` array
is made and the result is transitive by construction (not validated again). Transitive
percolation draws its pairs in the engine, only those the pass still needs: a seed gives the
same set on every machine. `p` is used rounded down to a multiple of `2⁻⁶⁴`.

## See also

- [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]]: what a generator returns
- [[docs/functions/pycauset.causet.md|pycauset.causet]]: causal sets sprinkled into a spacetime
- [[docs/classes/spacetime/pycauset.spacetime.md|pycauset.spacetime]]: the regions to sprinkle into
- [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: the Pauli-Jordan matrix of any order
- [[guides/Causal Sets.md|Causal Sets guide]]
