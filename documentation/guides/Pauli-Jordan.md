# The Pauli-Jordan Matrix

The Pauli-Jordan function $i\Delta = i(K_R - K_A)$ of a causal set is the commutator of a free
scalar field on it, and its eigendecomposition gives the Sorkin-Johnston vacuum. In PyCauset it
is a multiple of `C - C.T` (2D) or `L - L.T` (4D): a lazy view over the bits of the causal or
link matrix, so building it costs nothing and its products with vectors run on the bits.
`pc.pauli_jordan(c)` (or `c.pauli_jordan()`) builds it; the expressions below are what it
returns. Every block runs as written.

## Build it

The massless retarded propagator $K_R$ is a multiple of the causal matrix $C$ in 2D and of the
link matrix $L$ in 4D (S. Johnston, 2008 and 2009), and $K_A = K_R^T$:

| dimension | $K_R$ | $i\Delta$ |
|---|---|---|
| 2 | $\tfrac12 C$ | `0.5j * (C - C.T)` |
| 4 | $\tfrac{\sqrt{\rho}}{2\pi\sqrt6} L$ | `1j * a * (L - L.T)`, `a = np.sqrt(c.density) / (2 * np.pi * np.sqrt(6))` |

$\rho$ is the sprinkling density, `c.density` (`n` over the diamond's volume).

```python
import pycauset as pc
import numpy as np

c = pc.causet(n=600, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1)
C = c.C

iD = pc.pauli_jordan(c)    # the same as 0.5j * (C - C.T)
iD = 0.5j * (C - C.T)      # complex128 AntiSymmetricMatrix: a view over C's bits
D = 0.5 * (C - C.T)        # the real antisymmetric Delta (iD = 1j * D), also over the bits
assert iD.is_lazy and D.is_lazy

y = iD @ pc.ones(600, dtype="complex128")   # a product reads the bits, nothing n x n is stored
```

In 4D the links take the place of `C`:

```python
c4 = pc.causet(n=1000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
L = c4.links()                                   # a bool TriangularMatrix, one bit per pair
a = np.sqrt(c4.density) / (2 * np.pi * np.sqrt(6))
D4 = a * (L - L.T)                               # real antisymmetric, a view over L's bits
iD4 = 1j * D4                                    # what pc.pauli_jordan(c4) returns
```

## The whole spectrum

$i\Delta$ is Hermitian: its eigenvalues are real and come in $\pm\lambda$ pairs. `eigvalsh` and
`eigh` solve it with LAPACK (`zheevd`, at NumPy's speed):

```python
w = pc.eigvalsh(iD)        # all 600 eigenvalues, ascending (float64)
w, V = pc.eigh(iD)         # and the orthonormal eigenvectors (complex128, 600 x 600)
```

complex64 needs half the memory and is about twice as fast. Single-precision input is solved in
single precision (NumPy solves it in double): eigenvalues to about 1e-6 of the largest.

```python
iD32 = 0.5j * (C - C.T).astype("complex64")      # complex64, still over C's bits
w32 = pc.eigvalsh(iD32)                          # float32
assert np.allclose(np.asarray(w32), np.asarray(w), atol=1e-5 * float(np.abs(np.asarray(w)).max()))
```

The real antisymmetric $\Delta$ has the eigenvalues $\pm i\lambda$. `eigvals_skew(D, k)` and
`eig_skew(D, k)` return the `k` largest, `+i` first within a pair (the same dense solve, whatever
`k` is). They take `iD` itself too, and then return its eigenvalues (real, as complex values):
`pc.eigvals_skew(iD, k)` is `1j * pc.eigvals_skew(D, k)`.

```python
lam = np.asarray(pc.eigvals_skew(D, 10))    # +i l1, -i l1, +i l2, -i l2, ...
top = np.sort(np.asarray(w))[::-1][:5]      # the 5 largest eigenvalues of iD
assert np.allclose(lam.imag[::2], top)
```

The positive part of the spectrum is the Sorkin-Johnston Wightman function
$W = \sum_{\lambda > 0} \lambda\, v v^\dagger$ (dense: here computed in NumPy):

```python
w, V = np.asarray(w), np.asarray(V)
pos = w > 0
W = (V[:, pos] * w[pos]) @ V[:, pos].conj().T
assert np.allclose(W - W.T, np.asarray(iD))      # W - W^T is iD
```

## The largest eigenpairs of a large set

`pc.eigh(iD, k=10)` returns the 10 eigenpairs of largest magnitude: their eigenvalues (real,
by descending magnitude, a $\pm\lambda$ pair positive first) and unit eigenvectors (complex128,
n x 10). It works from products with vectors only, so iΔ is never written out: the products
read the bits, in RAM or in a file, and a set far larger than RAM works. `pc.eigvalsh(iD, k=10)`
returns the same values without the vectors (bit for bit; to rounding where k is so large for n
that the dense solve is faster and taken); the vectors cost no extra pass over the bits (n =
300,000, the bits in a 5.6 GB file, measured 2026-12-11: 75 s for the values, 78 s with the
vectors). From 32,768
elements each pass multiplies 4 vectors at once, so the 10 largest take 15-17 passes and a final
check of every pair with a fresh product.

```python
w, V = pc.eigh(iD, k=4)                     # l1, -l1, l2, -l2 and their eigenvectors
top = np.sort(np.abs(np.asarray(pc.eigvalsh(iD))))[::-1][:4]
assert np.allclose(np.abs(np.asarray(w)), top)
v = np.asarray(V)[:, 0]
assert np.allclose(np.asarray(iD) @ v, np.asarray(w)[0] * v, atol=1e-5 * top[0])
```

The tolerance `tol` (default 1e-6) bounds each pair's residual, $\|i\Delta v - \lambda v\| \le$
`tol` $|\lambda|$; an eigenvector's error is about that over the gap to the nearest other
eigenvalue. A truncated Sorkin-Johnston state keeps the largest eigenpairs:
$W_k = \sum_{\lambda > 0} \lambda\, v v^\dagger$ over the k returned. The solver keeps its Krylov
basis in RAM, 2m vectors of length n with m = max(64, 2k + 16) (n = 10⁶, k = 10: about 1 GB),
so k in the thousands at a million elements is beyond a 32 GB machine for now.

!!! warning "Repeated eigenvalues: use the full solve for regular orders"
    The top-k solver can return a repeated eigenvalue fewer times than it occurs, with no error:
    every pair it returns is a true eigenpair, but a missing copy cannot be detected from them.
    Sprinkled causal sets have no exact repeats in practice. Regular orders do: lattices, grids,
    `synthetic.product_order`, highly symmetric posets. For those, use `pc.eigh(iD)` without `k`
    (in RAM), or check the top of the spectrum against it at a smaller size.

Keep iΔ lazy for top-k (`pc.pauli_jordan(c)`, `0.5j * (C - C.T)`): its products read the bits.
A stored iΔ (`.astype("complex64")`, `pc.materialize`, a saved and loaded one) works too, but is
first copied once into a real antisymmetric matrix (4n² bytes, in a file when large) and its
products read that.

The real `D` works too: `pc.eig(D, k=10)` gives its eigenvalues $\pm i\lambda$ (complex, real
parts exactly 0, `+i` first) with the same vectors, and `pc.eigvals_arnoldi(D, k)` the values
alone. Without `k`, `eigh` and `eigvalsh` compute every eigenpair with LAPACK, which needs the
whole dense matrix in RAM (above).

## Sizes and costs

| what | call | memory | time |
|---|---|---|---|
| build iΔ, iΔ @ v | `0.5j * (C - C.T)`, `@` | C's bits only: n²/16 bytes (n = 10⁵: 0.6 GB) | O(1); one pass over the bits per product |
| all eigenvalues | `eigvalsh(iD)` | the dense matrix: 16 n² bytes in complex128, 8 n² in complex64 (n = 10,000: 1.6 / 0.8 GB) | O(n³) |
| all eigenpairs | `eigh(iD)` | the dense matrix, the n x n eigenvectors and LAPACK's workspace | O(n³) |
| the k largest, by the dense solve | `eigvals_skew(D, k)`, `eig_skew(D, k)` | the dense complex matrix (n = 12,000: 3.3 GB) | O(n³) whatever k (n = 12,000: about 3 minutes) |
| the k largest, iteratively | `eigvalsh(iD, k=k)`, `eigvals_arnoldi(D, k)` | the bits and 2m vectors of n doubles, m = max(64, 2k + 16) (n = 10⁶: 1 GB) | 15-17 passes for k = 10 (4 vectors a pass) and a final check |
| the k largest eigenpairs, iteratively | `eigh(iD, k=k)`, `eig(D, k=k)` | the same, and the n x k eigenvectors (n = 10⁶, k = 10: 160 MB) | the same passes (the vectors are the check's) |

Measured on 2026-12-06 on a Windows machine (Intel i9-10850K, 10 cores, NVMe drive) with a 4D
diamond of n = 1,000,000 elements (a 58 GiB causal matrix, twice the RAM): the 10 largest
eigenvalues of `0.5 * (C - C.T)` in 344 s, 15 passes over the file of about 19 s each and the
final check (a one-vector Arnoldi solver took 747 s, 31 passes). Besides the file's pages, the
solver holds its Krylov basis (about 1 GB) and the passes' read buffers (up to a quarter of the
available memory). (The links of so large a set are O(n³) bit work, hours to days.) The dense
solvers run at NumPy's speed (the same LAPACK); building iΔ is 240-2,000x faster than the dense
NumPy route and its products up to 11x
([BENCHMARKS.md](https://github.com/BrorH/pycauset/blob/main/BENCHMARKS.md) has the machines and
sizes).

See also [[docs/functions/pycauset.eigh.md|eigh]], [[docs/functions/pycauset.eigvalsh.md|eigvalsh]],
[[docs/functions/pycauset.eigvals_skew.md|eigvals_skew]],
[[docs/functions/pycauset.eigvals_arnoldi.md|eigvals_arnoldi]] and
[[guides/Lazy Evaluation|Lazy Evaluation]] (which expressions stay over the bits).
