---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.eigvals_arnoldi

```python
pycauset.eigvals_arnoldi(a, k, m=None, tol=None, dtype=None)
```

The `k` eigenvalues of largest magnitude by a restarted Krylov method.

`a` is read only through matrix-vector products, so it is never copied (a pending product
`A @ B` is computed first, once): any structure and real dtype, in RAM or in a file, and
lazy closures such as `C - C.T` read C's bits. A complex `a` whose values are all imaginary
(the Pauli-Jordan iD, in any class) or all real is solved as that real matrix (read once into
a real copy, unless it is a closure), the values times i or 1.
Symmetric and antisymmetric input (both detected exactly: the class, else every element)
take a block Krylov-Schur solver; everything else implicitly restarted Arnoldi (Spectra,
MPL-2.0) while the matrix stays in memory, and the same block solver with a general
projection (its complex values from the real Schur form, in conjugate pairs) where it is read
past the memory (a view counts its own window): in memory Arnoldi is 3-12x faster on a
crowded spectrum, past the memory a pass is a read of the file and the block solver needs
about 7x fewer (the 4 largest eigenvalues of a 7.2 GB float64 file at 2.1x the free memory:
69 passes and 441 s against 10 and 63 s; EIGEN_PAST_RAM.md). Both return the top k to `tol`;
which one runs depends on the free memory, as every route past it. Deterministic: the
starting vectors come from a fixed seed (the same on every
platform), and for the lazy causal closures and the packed classes (symmetric, antisymmetric,
triangular) the values do not depend on the thread count; a dense matrix's products go
through BLAS, whose sums can change in the last digit with the thread count. Where the Krylov
basis would span the whole space (n below the subspace size m, or k about n / 2 or more for
symmetric and antisymmetric input) a dense solver gives the values, exactly, from less
memory. A triangular (the causal matrix, `C.T`), diagonal or identity matrix's eigenvalues are its
diagonal entries, read exactly without iterating; the zero matrix's are zeros.

The cost is the number of passes over `a`: out of core, each one reads `a`'s file once. The
lazy closures `k * (C - C.T)` and `k * (C + C.T)` of a causal matrix of 32,768 elements or
more are multiplied by 4 vectors in one pass over C's bits (each product bit for bit the
single one; out of core such a pass costs about one single product): the 10 largest
eigenvalues of a 4D Pauli-Jordan matrix take 15-17 passes and a final check of about three
passes' time (the Arnoldi solver this replaced took 31; n = 10^6, a 62.5 GB file: 5.7 minutes
against 10.4 on a 10-core machine with an NVMe drive). Other matrices take one product per
pass: about 30 for k = 10.

Accuracy: a value is returned when its residual passes `tol` (see `tol`), which makes it an
exact eigenvalue of a matrix within that residual of `a` (2-norm). For a normal `a`
(symmetric, skew-symmetric such as `C - C.T`) that bounds its error. For a non-normal `a` it
does not, and no residual test can: such a matrix's eigenvalues can move far under
perturbations at rounding level. A causal matrix stored dense (nilpotent: every eigenvalue
0) gives values of modulus 0.08-7 at n = 60-2,000, each an exact eigenvalue of a matrix
within about 1e-15 ||a|| of it. For such matrices use `eigvals` (dense, balanced first:
exact zeros there) or keep the triangular class. Every returned value is checked once more
with a fresh product of its Ritz vector (Arnoldi's too: on a non-normal tridiagonal Toeplitz
it converged to values of modulus 28-30 for a matrix of norm 3.7); a value that fails raises
RuntimeError.

Non-symmetric `a` (Arnoldi): every returned value is an eigenvalue to `tol`, but the set is
the largest the method converged to, not certainly the k largest. Where many eigenvalues
share nearly one modulus (the edge of a random matrix's spectrum: 53.59, 53.15, 53.08) it
can return a slightly smaller one in place of a larger (n = 1025, k <= 10: about 1 value in
7; SciPy's ARPACK `eigs` 1 in 3). No residual test detects a value that was never found; a
larger m makes it rarer, and `eigvals` finds every eigenvalue where n allows.

Repeated eigenvalues: a Krylov method sees as many copies of an eigenvalue as it has start
vectors (one start vector spans one direction of each eigenspace). The symmetric and
antisymmetric solver starts from blocks of 4, and when a converged value shows as many
copies as its start vectors it adds 4 fresh random directions and goes on, so every copy
among the k largest comes back (5 to 12 copies of one value; ten within 1e-9 of 1 among 390
values in [-0.5, 0.5], k = 10: ten 1s). Arnoldi (general `a`) starts from one vector and
can return a repeated eigenvalue once; `eigvals` finds every eigenvalue where n allows.

## Parameters

* **a** (*matrix*): Square, real.
* **k** (*int*): How many eigenvalues (1 <= k <= n).
* **m** (*int, optional*): The Krylov subspace size (vectors of length n kept; the block solver keeps two arrays of m, the vectors and their products: 1 GB at n = 10^6 and m = 64). Default: max(64, 2k + 16) for symmetric and antisymmetric `a` (blocks of 4 vectors, 16 from 8 GB stored: max(256, 2k + 64); one vector would find one copy of a repeated eigenvalue), max(4k + 20, 60) for Arnoldi (non-symmetric input: on a crowded spectrum, such as a random matrix's disc, 2k + 1 took 1-9x the restarts at random across tol and seeds, and more often returned a value just below the k-th largest). A given m, and the default, is raised to at least 2k + 2b for symmetric and antisymmetric `a` with blocks of b, to k + 2 and 2k + 1 for Arnoldi, and lowered to at most n.
* **tol** (*float or None*): (None: 1e-6, as for every values-only call.) The relative residual each eigenvalue w must reach for its unit Ritz vector x: symmetric and antisymmetric `a`, `||a x - w x|| <= tol * max(|w|, 3.7e-11 |w_1|)` (w_1 the largest), or `<= 64 eps sqrt(n) |w_1|`, the rounding level of a product, which a value near 0 (k above the rank) cannot get below (such a value is then accurate to that, absolutely); other `a` (Arnoldi), `||a x - w x|| <= tol * max(|w|, 3.7e-11)`, an absolute floor (a matrix of norm below about 1e-5 is better scaled up first). In (0, 1). For symmetric and other normal `a`, the relative accuracy of each eigenvalue. float32 `a` is multiplied in single precision: a tol below 1.19e-07 raises ValueError, and residuals stop near 1e-7 of the largest value: the floor is then `4 eps32 sqrt(n) |w_1|` (eps32 = 1.19e-07; 1.4e-5 of |w_1| at n = 900), the rounding of a single-precision product (convert to float64 for more digits). Scales from about 1e-280 to 1e300 are handled (sums of squares are rescaled by powers of two, exactly); below that the products themselves lose digits (subnormal numbers), and the solver raises rather than return them.
* **dtype** (*dtype or None*): The working dtype (None: `a`'s own; float32 input is solved in float32, never promoted silently). `dtype="float64"` (complex128 for complex input: a real dtype for complex input raises TypeError, as it would drop the imaginary parts) solves in double precision, reading `a` as `a.astype(dtype)` does. With no `tol`, single-precision input (float16, float32, complex64) gives a `PyCausetWarning` (once per call site) that names this flag; a `tol` of your own gives none.

## Returns

* **DenseVector**: Length k, by descending magnitude (ties by real part, then imaginary part): real for symmetric `a`, complex otherwise; single precision (float32, complex64) for single-precision `a`, else double. Antisymmetric `a`: purely imaginary values (real parts exactly 0), each pair +i mu before -i mu.

## Raises

* **RuntimeError**: No convergence to `tol` (increase m or tol), a value that failed its residual check (unconverged values are never returned), or an inf or nan in `a`.
* **ValueError**: Non-square `a`, k / m below 1, k above n, `tol` not in (0, 1), or below float32's precision for float32 `a`.
* **TypeError**: A complex matrix whose values are neither all real nor all imaginary, or k / m not an integer.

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

* [[docs/functions/pycauset.eigvals.md|pycauset.eigvals]]: eigenvalues of a general matrix
* [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: eigenvalues of a symmetric or Hermitian matrix
* [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]: the k largest eigenvalues of a skew-symmetric matrix
* [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]
