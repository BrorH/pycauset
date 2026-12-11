# The Pauli-Jordan Matrix

The Pauli-Jordan function $i\Delta = i(K_R - K_A)$ is the commutator of a free scalar field, and
on a causal set it is a matrix: the difference of the retarded and advanced propagators. Its
eigendecomposition defines the Sorkin-Johnston (SJ) vacuum, a distinguished quantum state built
from the causal order alone. This guide builds $i\Delta$ for a sprinkled set, computes its whole
spectrum in RAM, and computes its largest eigenpairs for sets far larger than RAM.

In PyCauset $i\Delta$ is a multiple of `C - C.T` (2D) or `L - L.T` (4D), and it is a lazy view
over the bits of the causal or link matrix: building it costs nothing, nothing $n \times n$ is
written, and its products with vectors read the bits directly. That is what makes the spectrum
of a million-element causal set a computation you can run on a desktop.

## Build it

The massless retarded propagator $K_R$ is a multiple of the causal matrix $C$ in 2D and of the
link matrix $L$ in 4D (S. Johnston, 2008 and 2009), and $K_A = K_R^T$:

| dimension | $K_R$ | $i\Delta$ |
|---|---|---|
| 2 | $\tfrac12 C$ | `0.5j * (C - C.T)` |
| 4 | $\tfrac{\sqrt{\rho}}{2\pi\sqrt6} L$ | `1j * a * (L - L.T)`, `a = np.sqrt(c.density) / (2 * np.pi * np.sqrt(6))` |

$\rho$ is the sprinkling density, `c.density` (n over the diamond's volume).
[[docs/functions/pycauset.pauli_jordan.md|pc.pauli_jordan(c)]] (or `c.pauli_jordan()`) picks
the formula from the set's dimension and returns the expression in the last column:

```python
import numpy as np
import pycauset as pc

c = pc.causet(n=600, spacetime=pc.spacetime.MinkowskiDiamond(2), seed=1)
C = c.C

iD = pc.pauli_jordan(c)    # the same as 0.5j * (C - C.T)
print(type(iD).__name__, iD.dtype, iD.is_lazy)   # AntiSymmetricMatrix complex_float64 True
D = 0.5 * (C - C.T)        # the real antisymmetric Delta (iD = 1j * D), also a view over the bits

y = iD @ pc.ones(600, dtype="complex128")   # a product reads the bits; nothing n x n is stored
print(y.shape)                              # (600,)
```

(`complex_float64` is PyCauset's name for NumPy's `complex128`.) In 4D the links take the place
of `C`; computing them is a one-off bit kernel, and the result is again a view:

```python
c4 = pc.causet(n=1000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
iD4 = pc.pauli_jordan(c4)                        # 1j * a * (L - L.T) over the bits of the links
L = c4.links()
a = np.sqrt(c4.density) / (2 * np.pi * np.sqrt(6))
print(np.allclose(np.asarray(iD4), np.asarray(1j * a * (L - L.T))))   # True
```

For a bare causal matrix, or a set built from a matrix, pass the dimension and (in 4D) the
density yourself: `pc.pauli_jordan(C, d=4, density=rho)`. Other dimensions raise
`ValueError`: the massless propagator is known in 2 and 4.

## The whole spectrum

$i\Delta$ is Hermitian, so its eigenvalues are real, and since $\Delta$ is real and
antisymmetric they come in pairs $\pm\lambda$. `eigvalsh` and `eigh` compute all of them with
LAPACK (`zheevd`, the routine NumPy calls, at NumPy's speed):

```python
w = pc.eigvalsh(iD)        # all 600 eigenvalues, ascending (float64)
w, V = pc.eigh(iD)         # and the orthonormal eigenvectors (complex128, 600 x 600)
w = np.asarray(w)
print(np.allclose(np.sort(w), np.sort(-w)))   # True: the spectrum is symmetric
print(round(w.max(), 2))                      # 131.97
```

The positive part of the spectrum is the SJ Wightman function,
$W = \sum_{\lambda > 0} \lambda\, v v^\dagger$. It is dense, so here it is assembled in NumPy:

```python
V = np.asarray(V)
pos = w > 0
W = (V[:, pos] * w[pos]) @ V[:, pos].conj().T
print(np.allclose(W - W.T, np.asarray(iD)))    # True: W - W^T is iD
```

The figure shows the positive eigenvalues of three 2D sprinkles divided by n. They fall on one
curve: the spectrum grows in proportion to n, and below the largest eigenvalue it falls off
close to $n / (2\pi k)$ for the k-th, until the last eigenvalues bend away towards zero (the
discreteness scale). Script: `tools/figures/pauli_jordan_spectrum.py`.

![Positive Pauli-Jordan eigenvalues over n against their rank, for n = 500, 1000 and 2000](../docs/assets/figures/pauli_jordan_spectrum.png)

### Single precision

complex64 needs half the memory and solves up to about twice as fast as complex128 (the n = 3000
rows of BENCHMARKS.md). Single-precision input is solved in single precision, as NumPy does, with
eigenvalues correct to about 1e-6 of the largest:

```python
iD32 = 0.5j * (C - C.T).astype("complex64")      # complex64, still over C's bits
w32 = np.asarray(pc.eigvalsh(iD32))              # float32
print(w32.dtype, np.allclose(w32, w, atol=1e-5 * abs(w).max()))   # float32 True
```

### The real form

The real antisymmetric $\Delta$ has the eigenvalues $\pm i\lambda$.
[[docs/functions/pycauset.eigvals_skew.md|eigvals_skew(D, k)]] and
[[docs/functions/pycauset.eig_skew.md|eig_skew(D, k)]] return the `k` largest, `+i` first
within a pair (by the same dense solve, whatever `k` is). Given `iD` itself they return its
eigenvalues (real, as complex values): `pc.eigvals_skew(iD, k)` is `1j * pc.eigvals_skew(D, k)`.

```python
lam = np.asarray(pc.eigvals_skew(D, 10))    # +i l1, -i l1, +i l2, -i l2, ...
top = np.sort(w)[::-1][:5]                  # the 5 largest eigenvalues of iD
print(np.allclose(lam.imag[::2], top))      # True
```

## The largest eigenpairs of a large set

The whole spectrum needs the dense $n \times n$ matrix in RAM: 16 n² bytes in complex128, 26 GB
at n = 40,000. Most physics needs only the top of the spectrum (a truncated SJ state, the
leading modes), and for that PyCauset has a block Krylov solver that touches $i\Delta$ only
through products with vectors, which read the bits:

```python
w, V = pc.eigh(iD, k=4)            # the 4 eigenpairs of largest magnitude: l1, -l1, l2, -l2
w, V = np.asarray(w), np.asarray(V)
print(w.round(3))                  # [ 131.97  -131.97    45.653  -45.653]
print(V.shape, V.dtype)            # (600, 4) complex128
v = V[:, 0]
print(np.allclose(np.asarray(iD) @ v, w[0] * v, atol=1e-5 * w[0]))   # True
```

`pc.eigh(iD, k=k)` returns the k eigenpairs of largest magnitude (values real and by descending
magnitude, a $\pm\lambda$ pair positive first; unit eigenvectors, complex128, n x k), and
`pc.eigvalsh(iD, k=k)` the values alone. Because iΔ is never written out, the set can be larger
than RAM: the products read the causal matrix from its file, one pass per block of vectors.
The vectors cost no extra pass: on a 2D sprinkle of n = 300,000 (a 5.6 GB file) the 10 largest
eigenvalues took 75 s and the same with eigenvectors 78 s (BENCHMARKS.md, "Top-k eigenpairs
from a file").

The tolerance `tol` (default 1e-6) bounds each pair's residual,
$\|i\Delta v - \lambda v\| \le$ `tol` $|\lambda|$; an eigenvector's error is about that over
the gap to the nearest other eigenvalue. A truncated SJ state keeps the largest eigenpairs:
$W_k = \sum_{\lambda > 0} \lambda\, v v^\dagger$ over the k returned.

From 32,768 elements each pass multiplies 4 vectors at once, so the 10 largest take 15-17
passes and a final check of every pair with a fresh product. The solver keeps its Krylov basis
in RAM, 2m vectors of length n with m = max(64, 2k + 16) (n = 10⁶, k = 10: about 1 GB), so k in
the thousands at a million elements is beyond a 32 GB machine.

!!! warning "Repeated eigenvalues: use the full solve for regular orders"
    The top-k solver can return a repeated eigenvalue fewer times than it occurs, with no error:
    every pair it returns is a true eigenpair, but a missing copy cannot be detected from them.
    Sprinkled causal sets have no exact repeats in practice. Regular orders do: lattices, grids,
    `synthetic.product_order`, highly symmetric posets. For those, use `pc.eigh(iD)` without `k`
    (in RAM), or check the top of the spectrum against it at a smaller size.

Keep iΔ lazy for top-k (`pc.pauli_jordan(c)`, `0.5j * (C - C.T)`): its products read the bits.
A stored iΔ (`.astype("complex64")` of the whole expression, `pc.materialize`, a saved and
loaded one) works too, but is first copied once into a real antisymmetric matrix (4n² bytes, in
a file when large) and its products read that.

The real `D` works too: `pc.eig(D, k=10)` gives its eigenvalues $\pm i\lambda$ (complex, real
parts exactly 0, `+i` first) with the same vectors, and
[[docs/functions/pycauset.eigvals_arnoldi.md|pc.eigvals_arnoldi(D, k)]] the values alone.

## Sizes and costs

| what | call | memory | time |
|---|---|---|---|
| build iΔ, iΔ @ v | `pc.pauli_jordan(c)`, `@` | C's bits only: n²/16 bytes (n = 10⁵: 0.6 GB) | O(1); one pass over the bits per product |
| all eigenvalues | `eigvalsh(iD)` | the dense matrix: 16 n² bytes in complex128, 8 n² in complex64 (n = 10,000: 1.6 / 0.8 GB) | O(n³) |
| all eigenpairs | `eigh(iD)` | the dense matrix, the n x n eigenvectors and LAPACK's workspace | O(n³) |
| the k largest, by the dense solve | `eigvals_skew(D, k)`, `eig_skew(D, k)` | the dense complex matrix (n = 12,000: 3.3 GB) | O(n³) whatever k |
| the k largest, iteratively | `eigvalsh(iD, k=k)`, `eigvals_arnoldi(D, k)` | the bits and 2m vectors of n doubles, m = max(64, 2k + 16) (n = 10⁶: 1 GB) | 15-17 passes for k = 10 and a final check |
| the k largest eigenpairs, iteratively | `eigh(iD, k=k)`, `eig(D, k=k)` | the same, and the n x k eigenvectors (n = 10⁶, k = 10: 160 MB) | the same passes |

The numbers behind this (BENCHMARKS.md, Windows 11, i9-10850K, 10 cores, 32 GB, NVMe drive):

- **A million elements.** A 4D sprinkle of n = 1,000,000, its causal matrix a 62.5 GB file,
  twice the RAM: the 10 largest eigenvalues of `0.5 * (C - C.T)` in 344 s, 15 passes over the
  file of about 19 s each and a final check. Besides the file's pages, the solver held its
  Krylov basis (about 1 GB) and its read buffers (up to a quarter of the available memory). The
  links of so large a set are $O(n^3)$ bit work, hours to days, so the run timed the solver on
  `0.5 * (C - C.T)`, the 2D formula, rather than on the 4D one.
- **Against NumPy and SciPy**, at n = 1000 / 3000: building iΔ is 238x / 1631x faster than the
  dense NumPy array (it is a view), `iD @ v` 2.1x / 11x, the 10 largest eigenpairs 1.8x / 11x
  faster than `scipy.sparse.linalg.eigsh` on the dense matrix (16x at n = 6,000, 19x at 10,000),
  and the full spectrum at NumPy's speed (the same LAPACK routine).

## See also

- [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]
- [[docs/functions/pycauset.eigh.md|pycauset.eigh]] and [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: the whole spectrum, or the top k
- [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]], [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]]
- [[guides/Causal Sets|Causal Sets]]: the causal matrix and sprinkling
- [[guides/Lazy Evaluation|Lazy Evaluation]]: which expressions stay over the bits
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]: the eigensolvers in general
- [[guides/Storage and Memory|Storage and Memory]]: file-backed matrices
