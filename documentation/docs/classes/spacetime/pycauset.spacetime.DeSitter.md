# pycauset.spacetime.DeSitter

```python
class pycauset.spacetime.DeSitter(dimension: int = 2, eta0: float = -2.0, eta1: float = -1.0, ell: float = 1.0)
```

de Sitter spacetime's flat (Poincaré, cosmological) patch,

$$ds^2 = \left(\frac{\ell}{\eta}\right)^2 \left(-d\eta^2 + d\vec x^{\,2}\right), \qquad \eta < 0,$$

on the causal diamond of its conformal chart between $(\eta_0, \vec 0)$ and $(\eta_1, \vec 0)$: the
points with $|\vec x| < \min(\eta - \eta_0, \eta_1 - \eta)$. Coordinates are the conformal ones
$(\eta, x_1, \dots, x_{d-1})$; `coordinates()` of a sprinkled set returns them.

Null curves are the same in conformally related metrics, so $u \prec v$ exactly when
$\eta_v > \eta_u$ and $(\eta_v - \eta_u)^2 > |\vec x_v - \vec x_u|^2$: the Minkowski diamond's
test on the conformal coordinates, with its 2D dominance sweeps and every other route. Sprinkling
is uniform in the de Sitter volume $(\ell / |\eta|)^d \, d\eta \, d^{d-1}x$, so the points crowd
towards $\eta_1$.

## Parameters

*   **dimension** (*int*): $d \ge 2$.
*   **eta0**, **eta1** (*float*): the diamond's tips in conformal time, $\eta_0 < \eta_1 < 0$
    (`ValueError` otherwise). Physical time runs as $-\ell \log(-\eta)$: the diamond spans
    $\ell \log(\eta_0 / \eta_1)$ of it at its centre.
*   **ell** (*float*): the de Sitter radius $\ell > 0$.

## Methods

*   **dimension()**, **is_causal(u, v)**, **sprinkle(n, seed=None, \*, density=None)**, **boundary()**,
    **display_axes()** (`["eta", "x", ...]`): as for
    [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]], in the
    conformal chart.
*   **volume()** → *float*: the integral of $(\ell / |\eta|)^d$ over the conformal diamond.
*   **log_volume()** → *float*: the natural log of the volume, finite in every dimension.
*   **conformal_factor(eta)**: $\Omega(\eta) = \ell / |\eta|$ (NumPy arrays too).

The 4D `pauli_jordan` uses the flat-space link formula with the set's density; whether it
approximates the de Sitter propagator is for the user to judge.

## Example

```python
import pycauset as pc

st = pc.spacetime.DeSitter(4, eta0=-2.0, eta1=-1.0)
print(round(st.volume(), 4))                   # 0.0279
c = st.sprinkle(3000, seed=1)
print(round(c.myrheim_meyer_dimension(), 1))   # 4.0
```

## See also

* [[docs/classes/spacetime/pycauset.spacetime.FLRW.md|FLRW]]
* [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]
