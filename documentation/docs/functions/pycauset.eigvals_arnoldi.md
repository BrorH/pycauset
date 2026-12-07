<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvals_arnoldi

```python
pycauset.eigvals_arnoldi(a, k, m=None, tol=1e-06)
```

The `k` eigenvalues of largest magnitude by a restarted Krylov method.

`a` is read only through matrix-vector products, so it is never copied or materialized: any
structure and real dtype, in RAM or in a file, and lazy closures such as `C - C.T` read C's bits.
Symmetric and antisymmetric input (both detected exactly: the class, else every element)
take a block Krylov-Schur solver; everything else implicitly restarted Arnoldi (Spectra,
MPL-2.0). Deterministic: the starting vectors come from a fixed seed, and the values do not
depend on the thread count. Problems too small for a Krylov method use a dense solver. A
triangular (the causal matrix, `C.T`), diagonal or identity matrix's eigenvalues are its
diagonal entries, read exactly without iterating; the zero matrix's are zeros.

The cost is the number of passes over `a`: out of core, each one reads `a`'s file once. The
lazy closures `k * (C - C.T)` and `k * (C + C.T)` of a causal matrix of 32,768 elements or
more are multiplied by 4 vectors in one pass over C's bits (each product bit for bit the
single one; out of core such a pass costs about one single product): the 10 largest
eigenvalues of a 4D Pauli-Jordan matrix take 17-18 passes (the Arnoldi solver this replaced
took 31; n = 10^6, a 62.5 GB file: 6.3 minutes against 10.4 on a 10-core machine with an
NVMe drive). Other matrices take one product per pass: about 30 for k = 10.

Accuracy: a value is returned when its residual passes `tol` (see `tol`), which makes it an
exact eigenvalue of a matrix within that residual of `a` (2-norm). For a normal `a`
(symmetric, skew-symmetric such as `C - C.T`) that bounds its error. For a non-normal `a` it
does not, and no residual test can: such a matrix's eigenvalues can move far under
perturbations at rounding level. A causal matrix stored dense (nilpotent: every eigenvalue
0) gives values of modulus 0.08-7 at n = 60-2,000, each an exact eigenvalue of a matrix
within about 1e-15 ||a|| of it. For such matrices use `eigvals` (dense, balanced first:
exact zeros there) or keep the triangular class. For symmetric and antisymmetric `a` every
returned value is checked once more with a fresh product of its Ritz vector; a value that
fails raises RuntimeError.

Non-symmetric `a` (Arnoldi): every returned value is an eigenvalue to `tol`, but the set is
the largest the method converged to, not certainly the k largest. Where many eigenvalues
share nearly one modulus (the edge of a random matrix's spectrum: 53.59, 53.15, 53.08) it
can return a slightly smaller one in place of a larger (n = 1025, k <= 10: about 1 value in
7; SciPy's ARPACK `eigs` 1 in 3). No residual test detects a value that was never found; a
larger m makes it rarer, and `eigvals` finds every eigenvalue where n allows.

Repeated eigenvalues: a Krylov method sees as many copies of an eigenvalue as it multiplies
vectors in a pass (one start vector spans one direction of each eigenspace), so with one
product per pass an eigenvalue of multiplicity 2 or more is returned once, and the next
distinct value follows (a symmetric matrix with eigenvalues 5, 5, 5, 2: `k = 2` gives 5, 2;
NumPy 5, 5). The 4-vector passes see up to 4 copies. Each returned value is an eigenvalue to
`tol`; for multiplicities use `eigvalsh` or `eigvals_skew`.

## Parameters

* **a** (*matrix*): Square, real.
* **k** (*int*): How many eigenvalues (1 <= k <= n).
* **m** (*int, optional*): The Krylov subspace size (vectors of length n kept; the block solver keeps two arrays of m, the vectors and their products: 1 GB at n = 10^6 and m = 64). Default: max(2k + 1, 30) for one product per pass (from product counts on 4D Pauli-Jordan matrices: benchmarks/arnoldi_subspace.py), max(64, 2k + 16) for 4-vector passes (benchmarks/block_krylov_prototype.py). A given m is raised to at least 2k + 1 (2k + 2b for b vectors a pass) and lowered to at most n.
* **tol** (*float*): The relative residual each eigenvalue w must reach for its unit Ritz vector x: symmetric and antisymmetric `a`, `||a x - w x|| <= tol * max(|w|, 3.7e-11 |w_1|)` (w_1 the largest), or `<= 64 eps sqrt(n) |w_1|`, the rounding level of a product, which a value near 0 (k above the rank) cannot get below (such a value is then accurate to that, absolutely); other `a` (Arnoldi), `||a x - w x|| <= tol * max(|w|, 3.7e-11)`, an absolute floor (a matrix of norm below about 1e-5 is better scaled up first). Positive and finite. For symmetric and other normal `a`, the relative accuracy of each eigenvalue.

## Returns

* **DenseVector**: Length k, by descending magnitude (ties by real part, then imaginary part): float64 for symmetric `a`, complex_float64 otherwise. Antisymmetric `a`: purely imaginary values (real parts exactly 0), each pair +i mu before -i mu.

## Raises

* **RuntimeError**: No convergence to `tol` (increase m or tol), a value that failed its residual check (unconverged values are never returned), or an inf or nan in `a`.
* **ValueError**: Non-square `a`, k / m below 1, k above n, or `tol` not positive and finite.
* **TypeError**: A complex matrix, or k / m not an integer.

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

* [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]: all eigenvalues of a skew-symmetric matrix, in +-i pairs
* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: all eigenvalues of a symmetric matrix
