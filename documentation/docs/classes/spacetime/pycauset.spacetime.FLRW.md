# pycauset.spacetime.FLRW

```python
class pycauset.spacetime.FLRW(dimension: int = 2, p: float = 2/3, eta0: float = 1.0, eta1: float = 2.0)
```

A spatially flat FLRW universe with scale factor $a(t) = t^p$, $0 \le p < 1$ ($p = 1/2$
radiation, $p = 2/3$ matter, $p = 0$ Minkowski), written in conformal time
$\eta = t^{1-p} / (1-p)$:

$$ds^2 = a(\eta)^2 \left(-d\eta^2 + d\vec x^{\,2}\right), \qquad a(\eta) = \big((1-p)\,\eta\big)^{p/(1-p)},$$

on the causal diamond of the conformal chart between $(\eta_0, \vec 0)$ and $(\eta_1, \vec 0)$,
$0 < \eta_0 < \eta_1$. Coordinates are the conformal ones $(\eta, x_1, \dots, x_{d-1})$.

As for [[docs/classes/spacetime/pycauset.spacetime.DeSitter.md|DeSitter]], the order is the
Minkowski diamond's on the conformal coordinates (every route and shortcut applies) and sprinkling
is uniform in the FLRW volume $a(\eta)^d \, d\eta \, d^{d-1}x$.

## Parameters

*   **dimension** (*int*): $d \ge 2$.
*   **p** (*float*): the power of the scale factor, $0 \le p < 1$.
*   **eta0**, **eta1** (*float*): the diamond's tips in conformal time, $0 < \eta_0 < \eta_1$.

## Methods

*   As for [[docs/classes/spacetime/pycauset.spacetime.DeSitter.md|DeSitter]]: **volume()**, **log_volume()**,
    **conformal_factor(eta)** ($a(\eta)$), **is_causal**, **sprinkle**, **boundary()**,
    **display_axes()**.

## Example

```python
import pycauset as pc

st = pc.spacetime.FLRW(2, p=2/3, eta0=1.0, eta1=2.0)   # matter domination
print(round(st.volume(), 4))                           # 0.0347
print(st.conformal_factor(1.5))                        # 0.25 (a = (eta / 3)^2)
```

## See also

* [[docs/classes/spacetime/pycauset.spacetime.DeSitter.md|DeSitter]]
* [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]
