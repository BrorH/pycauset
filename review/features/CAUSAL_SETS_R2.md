# R2: the causal set as a poset, stored as points where it can be (design, for review)

Proposal, nothing built beyond the 2D operator (PR "R2: the 2D causal matrix computed from the
points"). The maintainer decides; review/R2.md §0 and §1a are the background.

> **Superseded in part (2026-12-13).** §4 (how it fits the engine), §4a (other spacetimes) and
> §5 (order of work) are replaced by the order layer: `documentation/internals/Order Layer.md`
> (reference) and `review/features/ORDER_LAYER.md` (design record, decisions, migration M1-M7).
> In particular there is no `PointsCausalMatrix` special case; `c.C` is a `RelationMatrix` over
> any representation, and 2-orders are points in a dominance space rather than a source of their
> own. §1-§3 and §6 (the poset view, natural labelling, `c.labels`, `st.sprinkle`, the decisions)
> stand.

## 1. The idea in one paragraph

A `CausalSet` is a finite partial order on elements 0 .. n-1, always naturally labelled (i
precedes j implies i < j). What it stores depends on how it was made: **points** for a
sprinkling, **bits** (today's strict upper-triangular bool matrix) for an order with no points,
and **two permutations** for a 2-order. Every computation asks the set for what it needs: a
relation, a row, a product with a block of vectors, the links. Each storage answers in its
cheapest way. The causal matrix `c.C` stays the object users compute with, but for a sprinkled
set it is computed from the points rather than read from disk.

## 2. The storages ("sources" of the order)

| source | made by | stored | `C X` | a relation | links |
|---|---|---|---|---|---|
| **points** | `st.sprinkle(n)`, points given by the user | n x d float64 + the spacetime (+ seed) | 2D: dominance sweep, O(n log n). 3D+: pairwise tests on the fly, O(n^2 / threads), no file | O(d) | 2D sweeps; 4D the research item in R2.md §3 |
| **bits** | a matrix, a poset string, growth models, percolation, an edited set | n^2 / 16 bytes (strict triangle) | today's bit kernels | one bit | today's `_transitive_reduction` |
| **2-order** | two permutations (random 2-orders) | 2 n integers | the 2D sweep (the same code: a 2-order *is* a 2D sprinkling up to coordinates) | O(1) | the 2D sweep |
| later: **links** | data posets (citation graphs) given as Hasse edges | the links | through the closure | | stored |

Rules:
- **Natural labelling always.** Input in another labelling is relabelled once on the way in
  (a topological sort: O(n + relations) from a relation list, O(n^2 / 64) from a bit matrix),
  and the set keeps the map from the user's labels to the natural ones (`c.labels`). The engine
  never sees anything but natural labels, so the triangle saving stays (the maintainer's lean,
  R2.md §1a).
- **Strict order inside.** `C` has a zero diagonal. The poset string's `X <= X` (rule 8) is
  read, not stored; `<=` and `<` give the same set.
- **Points are float64 and the relation is evaluated the same way everywhere** (R2.md §2). In
  2D it is the light-cone form (u and v both larger, rounded per point), so the stored matrix,
  the sweep and a single relation agree bit for bit.
- **A set never changes its order silently.** A points-backed `c.C` is read-only; writing into
  it raises and says to take `c.C.copy()` (bits) first. This replaces today's `_unchanged()`
  bookkeeping, which exists because `c.C` can be written while coordinates are regenerated
  from the seed.

## 3. What the user sees

```python
>>> st = pc.spacetime.MinkowskiDiamond(2)
>>> c = st.sprinkle(10**6, seed=1)      # also pc.sprinkle(st, 10**6, seed=1)
>>> c
CausalSet(n=1000000, points in MinkowskiDiamond(2), seed=1)
>>> pc.eigvalsh(c.pauli_jordan(), k=10)  # from the points: no 62 GB file
>>> c.coordinates()                      # stored now, not regenerated from the seed

>>> p = pc.causet("a<b, b<c, a<d")       # a poset string (the maintainer's rules)
>>> p.labels
['a', 'b', 'c', 'd']                    # the user's labels, in a natural order
>>> p.C                                  # bits: a small set
>>> pc.causet(C)                         # a causal matrix (relabelled when not natural)
>>> pc.causet(links=[(0, 1), (1, 2)])    # Hasse edges, closed into bits
```

- `pc.causet(n=..., spacetime=...)` stops sprinkling (sprinkling belongs to the spacetime,
  R2.md §1a); it raises and names `st.sprinkle`. Pre-alpha: no alias kept.
- `c.spacetime` and `c.coordinates()` exist only for a points-backed set; for others they
  raise a ValueError that says the set has no embedding.
- `c.C` keeps every operation it has today. For a points-backed set, products, transposes,
  the closures `C +- C^T`, rows, sums and the top-k eigensolvers run on the points. Anything
  that needs every element at once (`C @ C`, `inv`, a dense `eig`) writes the bits out first,
  under today's memory guard, with a warning naming the size (no silent n^2 work).
- Saving writes the points (or the permutations), never the bits of a points-backed set: a
  10^6-element sprinkle is 16 MB on disk instead of 62 GB.

## 4. How it fits the engine

*(Superseded: see the order layer, top of this page.)*

- `c.C` of a points-backed set is a new engine class, `PointsCausalMatrix` (bool, strict upper
  triangular, `MatrixBase`), whose storage is the points. The dispatcher learns one rule:
  products with vectors and blocks go to its operator (the `BlockOperator` seam added with the
  2D operator); every other operation converts it to bits first, under the memory guard. That
  keeps the class out of the dtype x structure x view rewrite (R2.md §3.2), which can absorb it
  later.
- Links: the derived-value cache holds them (`DerivedCache.hpp`). A generator that produces the
  links anyway (the 2D sweep, a growth model) seeds the cache: no second storage concept, so
  the project rule "no result caching outside the derived-value cache" holds unchanged.
- The `.pycauset` container gets a "points" payload (n x d float64, spacetime, seed) and a
  "permutations" payload; the bit payload stays for bit-backed sets.

## 4a. Other spacetimes

*(Superseded: see the order layer, top of this page.)*

What decides points-backed or bits-backed is the cost of one pair test, so a spacetime class
gives: sampling (with its volume element), a pair test, and optionally a map to Minkowski
coordinates. The sprinkle picks the storage from that; the user can override it.

| kind | examples | relation from points | storage |
|---|---|---|---|
| conformally flat (the map given) | de Sitter in conformal coordinates, FLRW | Minkowski's test on the mapped points; only the density differs | points, with the 2D sweep / the pairwise operator |
| any 2D spacetime with global null coordinates | 2D de Sitter, 2D black holes (Kruskal) | the 2D dominance sweep | points |
| a cheap closed-form test | global de Sitter / AdS (embedding inner product), periodic directions (images) | the pairwise operator with that test | points (the 4D trade-off, §6) |
| no closed form | 4D Schwarzschild, a generic metric | geodesics per pair: too slow per pass | bits, computed once; points kept too (plots, embedding) |

The parked spacetime library (`experimental/physics`) is the starting point.

## 5. Order of work

*(Superseded: see the order layer, top of this page.)*

1. `PointsCausalMatrix` for 2D: matvec, block products, transpose, closures, rows, to-bits;
   `eigh` / `eigvals(..., k=)` through it. `st.sprinkle` returns a points-backed set; save and
   load of points.
2. 3D and 4D points: the pairwise operator (threaded, time-sorted pruning), the same class.
3. `pc.causet(X)` for a matrix in any labelling, a poset string, and Hasse edges; `c.labels`.
4. 2-orders (random 2-orders as a generator; the 2D sweep reused).
5. Later: links from points in 4D (R2.md §3), curved spacetimes, the links source.

## 6. Decisions and open questions

- **2026-12-13 (maintainer):** `pc.causet(n=..., spacetime=...)` is removed in favour of
  `st.sprinkle(n)`; the user's labels are kept as `c.labels`.
- **2026-12-13 (maintainer), after review/features/POINTS_VS_BITS.md:** a sprinkled set stores
  its points only; `c.C` is computed from them; the bits are a derived value, built (with a
  one-line note of size and time) when a many-pass job would finish sooner with them and they
  fit, kept for later jobs; the user can force or forbid it (allowed by default). Never for
  products in 2D; always at once for spacetimes without a closed-form pair test.
