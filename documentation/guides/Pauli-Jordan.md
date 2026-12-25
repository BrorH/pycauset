# The Pauli-Jordan Matrix

Every causal set has a Pauli-Jordan matrix, built from its causal matrix in one line, whose
eigenvalues and eigenvectors describe a free quantum field living on the set. In physics terms,
$i\Delta$ is the commutator of a free scalar field, and its eigendecomposition gives the
Sorkin-Johnston (SJ) vacuum. This guide builds $i\Delta$ for a sprinkled set, computes its
spectrum, and then finds the largest eigenpairs of sets too big for a full solve.

## Build it

The massless retarded propagator $K_R$ is a multiple of the causal matrix $C$ in 2D and of the
link matrix $L$ in 4D (S. Johnston, 2008 and 2009), and $K_A = K_R^T$. In 2D,
$K_R = \tfrac12 C$. In 4D, $K_R = \frac{\sqrt{\rho}}{2\pi\sqrt6} L$, with $\rho$ the sprinkling
density. Then $i\Delta = i(K_R - K_A)$.
[`c.pauli_jordan()`](../docs/functions/pycauset.pauli_jordan.md) picks the formula from the
dimension of the set's spacetime:

```pycon
>>> import pycauset as pc
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(600, seed=6)
>>> iD = c.pauli_jordan()
>>> iD.shape
(600, 600)
>>> iD[0, 1]
0.5j
```

Event 0 precedes event 1, so $i\Delta_{01} = i/2$. In 2D the matrix is
$\tfrac{i}{2}(C - C^T)$: purely imaginary and Hermitian. It takes no memory of its own; its
entries are read from the bits of $C$ as they are needed.

## The whole spectrum

$i\Delta$ is Hermitian, so its eigenvalues are real, and since $\Delta$ is real and
antisymmetric they come in pairs $\pm\lambda$.
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) returns all of them in ascending
order, and [`pc.eigh`](../docs/functions/pycauset.eigh.md) the orthonormal eigenvectors with
them:

```pycon
>>> w = pc.eigvalsh(iD)
>>> w[0], w[-1]
(-131.29..., 131.29...)
>>> w, V = pc.eigh(iD)
>>> V.shape
(600, 600)
```

The positive part of the spectrum is the SJ Wightman function,
$W = \sum_{\lambda > 0} \lambda\, v v^\dagger$, and because $W$ is Hermitian, $W^T$
is its complex conjugate and $W - W^T$ gives back $i\Delta$.

The figure shows the positive eigenvalues of three 2D sprinkles divided by n. They fall on one
curve: the spectrum grows in proportion to n, so sets of different size compare after dividing
by n. Apart from the largest, the k-th eigenvalue is within a few percent of $n / (2\pi k)$,
until the smallest ones bend away towards zero, where the spacing of the events matters.

![Positive Pauli-Jordan eigenvalues over n against their rank, for n = 500, 1000 and 2000](../docs/assets/figures/pauli_jordan_spectrum.png)

## The largest eigenpairs of a large set

A full solve stores the dense matrix, $16 n^2$ bytes, and takes time growing as $n^3$: fine
for thousands of events, out of reach for hundreds of thousands. For a truncated SJ state or
the leading modes you need only the largest eigenpairs, and
[`pc.eigh`](../docs/functions/pycauset.eigh.md) and
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) find the `k` of largest magnitude when
given `k`:

```pycon
>>> w, V = pc.eigh(iD, k=4)
>>> w
DenseVector([ 131.29391051, -131.29391051,   45.62088015,  -45.62088015], dtype=float64)
>>> V.shape
(600, 4)
```

The eigenvalues come in pairs $\pm\lambda$ by descending magnitude, each pair positive then
negative (so `w[::2]` holds the positive ones), with unit eigenvectors. A truncated SJ
state keeps the positive ones. This needs only products of $i\Delta$ with vectors, which read
the bits of the causal matrix, so it works for a set larger than RAM whose matrix is kept in a
file ([[guides/Storage and Memory|Storage and Memory]]). A 2D sprinkle of 300,000 events gives
its 10 largest eigenvalues in about a minute on a desktop PC.

The option `tol` (1e-6 by default for `eigvalsh`, whose values are then good to about 1e-12, and 1e-10 for `eigh`) sets the accuracy: each returned pair has
$\|i\Delta v - \lambda v\| \le \mathrm{tol}\,|\lambda|$.

!!! warning "Repeated eigenvalues: use the full solve for regular orders"
    With `k`, a repeated eigenvalue can come back fewer times than it occurs, with no error:
    every pair returned is a true eigenpair, but a missing copy cannot be seen from them.
    Sprinkled sets have no exact repeats. Regular orders do (lattices,
    [`pc.synthetic.product_order`](../docs/functions/pycauset.synthetic.md), symmetric
    posets): use [`pc.eigh(iD)`](../docs/functions/pycauset.eigh.md) without `k` for them, or compare with it at a smaller size.

## In four dimensions

In 4D the link matrix takes the place of $C$, and the same calls give the spectrum:

```pycon
>>> c4 = pc.spacetime.MinkowskiDiamond(4).sprinkle(1000, seed=1)
>>> iD4 = c4.pauli_jordan()
>>> pc.eigvalsh(iD4, k=2)
DenseVector([ 246.83964342, -246.83964342], dtype=float64)
```

A set built from a causal matrix was not sprinkled: give `d` (or a `spacetime=` when you build
it) and, in 4D, the density yourself, as in [`pc.pauli_jordan(C, d=4, density=rho)`](../docs/functions/pycauset.pauli_jordan.md). Only 2 and 4
dimensions are implemented; other values raise `ValueError`.

## Memory and precision

| what | memory |
|---|---|
| $i\Delta$ itself | none beyond the causal matrix ($n^2/16$ bytes: one bit for each pair above the diagonal) |
| the whole spectrum | the dense matrix, $16 n^2$ bytes (1.6 GB at n = 10,000); the call peaks at about 2 times that for the values, 3 to 4 times with the vectors |
| the `k` largest | the causal matrix and the solver's working set, about 300 vectors of length n (2.4 GB at n = 10^6, k = 10; 470 MB measured at n = 200,000; [`pc.eigh`](../docs/functions/pycauset.eigh.md) gives the rule) |

A complex64 $i\Delta$ halves the dense matrix of the full solve (the call's peak falls to about
two thirds), at single precision: eigenvalues
correct to about 1e-6 of the largest.

```pycon
>>> pc.eigvalsh(iD.astype("complex64"))[-1]
131.29...
```

The [[guides/Performance Guide|Performance Guide]] has timings against NumPy and SciPy.

## See also

- [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]
- [[docs/functions/pycauset.eigh.md|pycauset.eigh]] and [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: the whole spectrum, or the top k
- [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]], [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]]: the same
  spectrum from the real antisymmetric $D = \tfrac12 (C - C^T)$, as $\pm i\lambda$ (rarely needed)
- [[guides/howto/Pauli-Jordan Spectrum|How to: the Pauli-Jordan spectrum]]
- [[guides/Causal Sets|Causal Sets]]: the causal matrix and sprinkling
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]: the eigensolvers in general
- [[guides/Storage and Memory|Storage and Memory]]: file-backed matrices
