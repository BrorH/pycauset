# pycauset.spacetime.KOrder

```python
class pycauset.spacetime.KOrder(k: int = 2)
```

The unit cube $[0, 1)^k$ under the dominance order: $u \prec v$ exactly when every coordinate
of $v$ is larger than the same coordinate of $u$. A sprinkle of $n$ points is a **random
$k$-order**, the intersection of $k$ random linear orders: `KOrder(2)` gives the random 2-orders
(2D Minkowski space in light-cone coordinates, on a square instead of a diamond), `KOrder(1)` a
chain. A pair is related in either direction with probability $2^{1-k}$.

The order uses comparisons only, so no pair is decided by rounding. In 2D the points answer
products, sums, ranks and the eigensolvers through the same dominance sweeps as the 2D diamond
([Sets of stored points](pycauset.CausalSet.md#sets-of-stored-points)).

## Parameters

*   **k** (*int*): $k \ge 1$. An integer (NumPy's too, or a float that holds one, such as `2.0`): another
    float, a string or a bool raises `TypeError`, $k < 1$ `ValueError`.

## Methods

*   **dimension()** → *int*: $k$.
*   **volume()** → *float*: 1; **log_volume()**: 0.
*   **is_causal(u, v)** → *bool*: whether every coordinate of `v` is larger than `u`'s.
*   **sprinkle(n, seed=None, \*, density=None)** → *[[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]]*: `n`
    points drawn uniformly in the cube, labelled in order of their first coordinate, stored as
    points; as for [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]].
*   **boundary()**, **display_axes()**: the square (k = 2) or the cube's edges (k = 3), none
    above; axis labels `["x0", "x1", ...]` up to k = 4.

`pauli_jordan` reads k as the dimension: `KOrder(2)` gives the 2D formula (2-orders are 2D
Minkowski in light-cone coordinates); for k = 4 the flat 4D link formula is used, which is not a
propagator of a random 4-order.

## Example

```python
import pycauset as pc

st = pc.spacetime.KOrder(2)
c = st.sprinkle(4000, seed=1)
print(round(c.relation_fraction(), 2))         # 0.5: related pairs, either way
print(round(c.myrheim_meyer_dimension(), 1))   # 2.0
print(st.is_causal([0.1, 0.2], [0.3, 0.4]))    # True
```

## See also

* [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]
* [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]]
