<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvals_arnoldi

```python
pycauset.eigvals_arnoldi(a, k, m=None, tol=1e-06)
```

The `k` eigenvalues of largest magnitude by a restarted Krylov method (Lanczos or Arnoldi).

`a` is read only through matrix-vector products, so it is never copied or materialized: any
structure and real dtype, in RAM or in a file, and lazy closures such as `C - C.T` read C's bits.
Implicitly restarted Lanczos for symmetric input (detected exactly), Arnoldi otherwise
(Spectra, MPL-2.0). Deterministic: the starting vector comes from a fixed seed. Problems too
small for a Krylov method use a dense solver.

The cost is the number of matrix-vector products: out of core, each one reads `a`'s file
once. With the default `m`, the 10 largest eigenvalues of the Pauli-Jordan matrix of a 4D
causal set take 31 products at n = 20,000-400,000 (`benchmarks/arnoldi_subspace.py`).

## Parameters

* **a** (*matrix*): Square, real.
* **k** (*int*): How many eigenvalues (1 <= k <= n).
* **m** (*int, optional*): The Krylov subspace size: m vectors of length n are kept (8 MB each at n = 10^6). Raised to at least 2k + 1, lowered to at most n. Default max(2k + 1, 30), from product counts on 4D Pauli-Jordan matrices: k = 4-10 took 31 products (m = 2k + 1: 31-324; at n = 400,000 and k = 10, 36), a larger m took m + 1. The top pair alone (k = 2) is cheaper with m = 10: 11 products.
* **tol** (*float*): The relative accuracy of each eigenvalue.

## Returns

* **DenseVector**: Length k, by descending magnitude (ties by real part, then imaginary part): float64 for symmetric `a`, complex_float64 otherwise.

## Raises

* **RuntimeError**: No convergence to `tol` (increase m or tol); unconverged values are never returned.
* **ValueError**: Non-square `a`, or k / m below 1.
* **TypeError**: A complex matrix.

## Examples

```python
import numpy as np
import pycauset as pc

rng = np.random.default_rng(0)
a = rng.standard_normal((300, 300))
s = a + a.T
w = pc.to_numpy(pc.eigvals_arnoldi(pc.matrix(s), k=5, tol=1e-10))
ref = np.linalg.eigvalsh(s)
assert np.allclose(w, ref[np.argsort(-np.abs(ref))][:5])
```

## See also

* [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]: skew-symmetric matrices, exact pairs
* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: all eigenvalues of a symmetric matrix
