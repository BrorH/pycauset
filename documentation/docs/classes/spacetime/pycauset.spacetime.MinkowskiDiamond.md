# pycauset.spacetime.MinkowskiDiamond

```python
class pycauset.spacetime.MinkowskiDiamond(dimension: int = 2)
```

The causal diamond (Alexandrov interval) between $p = (0, \vec 0)$ and $q = (1, \vec 0)$ in
$d$-dimensional Minkowski space ($c = 1$): the points with $|\vec x| < \min(t, 1 - t)$.
Coordinates are $(t, x_1, \dots, x_{d-1})$.

Sprinkling is uniform in the diamond (rejection sampling from its bounding box), and
$u \prec v$ exactly when $t_v > t_u$ and $(t_v - t_u)^2 > |\vec x_v - \vec x_u|^2$. One native
implementation does both.

## Parameters

*   **dimension** (*int*): $d \ge 2$ (one time and $d - 1$ space dimensions). An integer (NumPy's too, or a float that holds one, such as `4.0`): another float, a string or a bool raises `TypeError`, $d < 2$ `ValueError`.

    Sprinkling costs O($d$) a point in any dimension (2,000 points take about 0.03 s in $d = 400$).
    Up to $d = 6$ the points are drawn from the box around the diamond (only comparisons and
    products: the same bits on every machine); above, directly, through `pow`, `log` and `cos`,
    so their last bits can differ between C libraries.

## Methods

*   **dimension()** → *int*
*   **volume()** → *float*: $2 V_{d-1} (1/2)^d / d$, with $V_k$ the volume of the unit $k$-ball
    ($1/2$ in $d = 2$). A sprinkle at density $\rho$ has $\rho \cdot$ `volume()` points on average.
    Below the smallest double (0.0) past $d \approx 400$.
*   **log_volume()** → *float*: the natural log of the volume, finite in every dimension.
*   **is_causal(u, v)** → *bool*: whether point `u` is in the causal past of point `v`.
*   **sprinkle(n, seed=None, \*, density=None)** → *[[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]]*: `n`
    points drawn uniformly in the diamond, labelled in time order, stored as points (n × d
    float64) rather than as a causal matrix of n² / 2 bits; `c.C` is computed from them
    ([Sets of stored points](pycauset.CausalSet.md#sets-of-stored-points)). `density=` instead
    of `n` draws the number of points from a Poisson distribution with mean
    $\rho \cdot$ `volume()`. `seed` is an integer in $[0, 2^{64})$ or a string; `None` draws
    one, kept as `c.seed`. The same spacetime, `n` and seed give the same points.
*   **boundary()**, **display_axes()**: what the plots draw: the diamond's outline paths (its rim
    circle and the lines to its tips in 3D; an empty list above 3D), and the axis labels to
    display (`["t", "x"]` in 2D, up to `["t", "x", "y", "z"]` in 4D; `None` above 4D).

## Example

```python
import pycauset as pc

st = pc.spacetime.MinkowskiDiamond(4)
print(st.dimension(), round(st.volume(), 4))   # 4 0.1309
c = st.sprinkle(2000, seed=1)
print(round(c.myrheim_meyer_dimension(), 1))   # 4.0, the dimension read back from the order
p = st.sprinkle(2000, seed=1)                  # the same seed: the same points
print(p.relation_fraction() == c.relation_fraction())  # True
d2 = pc.spacetime.MinkowskiDiamond(2)
print(d2.is_causal([0.1, 0.0], [0.5, 0.2]))    # True: inside the future light cone
print(d2.display_axes())                       # ['t', 'x']
```

## See also

* [[docs/classes/spacetime/pycauset.spacetime.md|pycauset.spacetime]]
* [[docs/functions/pycauset.causet.md|pycauset.causet]]: a causal set from a causal matrix or a poset
* [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]]: `myrheim_meyer_dimension`, `coordinates`
* [[docs/functions/pycauset.plot_embedding.md|pycauset.plot_embedding]]: draw the sprinkle
* [[guides/Causal Sets.md|Causal Sets guide]]
