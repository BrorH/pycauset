# The Pauli-Jordan Matrix

The Pauli-Jordan function $i\Delta = i(K_R - K_A)$ is the commutator of a free scalar field. On
a causal set it is a matrix, the difference of the retarded and advanced propagators, and its
eigendecomposition defines the Sorkin-Johnston (SJ) vacuum, a quantum state built from the
causal order alone. This guide builds $i\Delta$ for a sprinkled set and finds its eigenvalues
and eigenvectors. For the whole spectrum use [`pc.eigh(iD)`](../docs/functions/pycauset.eigh.md);
for the largest few of a big set use `pc.eigh(iD, k=...)`.

## Build it

The massless retarded propagator $K_R$ is a multiple of the causal matrix $C$ in 2D and of the
link matrix $L$ in 4D (S. Johnston, 2008 and 2009), and $K_A = K_R^T$. In 2D,
$K_R = \tfrac12 C$. In 4D, $K_R = \frac{\sqrt{\rho}}{2\pi\sqrt6} L$, with $\rho$ the sprinkling
density (the number of elements over the volume of the region).
[`c.pauli_jordan()`](../docs/functions/pycauset.pauli_jordan.md) (or `pc.pauli_jordan(c)`)
chooses the formula from the set's dimension:

```pycon
>>> import pycauset as pc
>>> c = pc.causet(600, seed=1)
>>> iD = c.pauli_jordan()
>>> iD.shape
(600, 600)
>>> iD[0, 1]
0.5j
```

Element 0 precedes element 1, so $i\Delta_{01} = i/2$. The result is the antisymmetric complex
matrix $\tfrac{i}{2}(C - C^T)$, where $C$ is the causal matrix `c.C`. It is never stored: each
entry is read from the bits of $C$ when it is needed, so $i\Delta$ costs no memory of its own
([[guides/Lazy Evaluation|Lazy Evaluation]]).

A set built from a matrix has no spacetime to read the dimension from. Give the dimension `d`
and, in 4D, the density yourself with `pc.pauli_jordan(C, d=4, density=rho)`. Only 2 and 4
dimensions are implemented; other values raise `ValueError`.

## The whole spectrum

$i\Delta$ is Hermitian, so its eigenvalues are real, and since $\Delta$ is real and
antisymmetric they come in pairs $\pm\lambda$.
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) returns all of them in ascending
order, and [`pc.eigh`](../docs/functions/pycauset.eigh.md) the orthonormal eigenvectors with
them:

```pycon
>>> w = pc.eigvalsh(iD)
>>> w.shape
(600,)
>>> w[0], w[-1]
(-131.970280636..., 131.970280636...)
>>> w, V = pc.eigh(iD)
>>> V.shape
(600, 600)
```

The positive part of the spectrum is the SJ Wightman function,
$W = \sum_{\lambda > 0} \lambda\, v v^\dagger$, and $W - W^T$ gives back $i\Delta$.

The figure shows the positive eigenvalues of three 2D sprinkles divided by n. They fall on one
curve, so the spectrum grows in proportion to n and sets of different size compare after
dividing by n. Below the largest eigenvalue the k-th is close to $n / (2\pi k)$, until the last
eigenvalues bend away towards zero at the discreteness scale.

![Positive Pauli-Jordan eigenvalues over n against their rank, for n = 500, 1000 and 2000](../docs/assets/figures/pauli_jordan_spectrum.png)

### In four dimensions

In 4D the links take the place of `C`. Finding them is a one-off pass over the bits:

```pycon
>>> c4 = pc.causet(1000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
>>> iD4 = c4.pauli_jordan()
>>> pc.eigvalsh(iD4, k=2)
DenseVector([ 237.80994914, -237.80994914], dtype=float64)
>>> pc.pauli_jordan(c4.C, d=4, density=c4.density)[0, 17]
5.679043...j
```

The second call builds the same matrix from the bare causal matrix. (`k=2` asks for the two
largest eigenvalues; the next section explains it.)

## The largest eigenpairs of a large set

For a large set you often need only the largest eigenpairs, for a truncated SJ state or the
leading modes. [`pc.eigh`](../docs/functions/pycauset.eigh.md) and
[`pc.eigvalsh`](../docs/functions/pycauset.eigvalsh.md) take `k` for this. They find the `k`
eigenpairs of largest magnitude without forming a dense $n \times n$ matrix, using only the
products of $i\Delta$ with vectors:

```pycon
>>> w, V = pc.eigh(iD, k=4)
>>> w
DenseVector([ 131.97028064, -131.97028064,   45.65335217,  -45.65335217], dtype=float64)
>>> V.shape
(600, 4)
```

The pairs come by descending magnitude, a $\pm\lambda$ pair positive first, with unit
eigenvectors. A truncated SJ state keeps the positive ones:
$W_k = \sum_{\lambda > 0} \lambda\, v v^\dagger$ over the pairs returned.

Pass `c.pauli_jordan()` itself: its products read the causal matrix directly. A stored copy
(for example one made with [`pc.materialize`](../docs/functions/pycauset.materialize.md)) works
too but takes more memory. Because $i\Delta$ is never written out, the set can be larger than
RAM: the products read the causal matrix from its file ([[guides/Storage and Memory|Storage and Memory]]).

One option sets the accuracy:

- `tol`: the accuracy, 1e-6 by default. Each returned pair satisfies
  $\|i\Delta v - \lambda v\| \le$ `tol` $|\lambda|$, and an eigenvector's error is about that
  over the gap to the nearest other eigenvalue.

!!! warning "Repeated eigenvalues: use the full solve for regular orders"
    The top-k solver can return a repeated eigenvalue fewer times than it occurs, with no error:
    every pair it returns is a true eigenpair, but a missing copy cannot be detected from them.
    Regular orders have such repeats: lattices, grids,
    [`pc.synthetic.product_order`](../docs/functions/pycauset.synthetic.md), highly symmetric
    posets. For those, use `pc.eigh(iD)` without `k`, or check the top of the spectrum against
    it at a smaller size. A sprinkled causal set has no exact repeats, as its elements are at
    random positions.

## Sizes and costs

| what | memory | time |
|---|---|---|
| a product of $i\Delta$ with a vector | the bits of $C$ ($n^2/16$ bytes) | one pass over the bits |
| all eigenvalues or eigenpairs | the dense matrix: $16 n^2$ bytes in complex128 (1.6 GB at n = 10,000) | $O(n^3)$ |
| the `k` largest, with `k=` | the bits and a few dozen vectors of length n | a few dozen passes over the bits |

The full solve is a dense eigendecomposition, as in NumPy. The `k` largest need the Krylov
basis in RAM, so `k` in the thousands at a million elements is beyond a 32 GB machine. A 2D
sprinkle of 300,000 elements (a 5.6 GB causal matrix file) gives its 10 largest eigenvalues in
about a minute on a desktop PC. More timings, including comparisons with NumPy and SciPy, are
in the [[guides/Performance Guide|Performance Guide]].

## Precision

A complex64 $i\Delta$ needs half the memory of a complex128 one and is solved in single
precision, with eigenvalues correct to about 1e-6 of the largest:

```pycon
>>> iD32 = iD.astype("complex64")
>>> pc.eigvalsh(iD32)[-1]
131.97...
```

## Other solvers

The real antisymmetric $D = \tfrac12 (C - C^T)$ has the eigenvalues $\pm i\lambda$ (complex,
real parts exactly 0, `+i` first). Three functions work on it:

- [`pc.eigvals_skew`](../docs/functions/pycauset.eigvals_skew.md) and
  [`pc.eig_skew`](../docs/functions/pycauset.eig_skew.md): the `k` largest eigenvalues, and
  the eigenvectors with them, by the dense solve whatever `k` is.
- [`pc.eigvals_arnoldi`](../docs/functions/pycauset.eigvals_arnoldi.md): the `k` largest
  eigenvalues by the iterative solver.
- [`pc.eig`](../docs/functions/pycauset.eig.md) with `k`: the iterative solver, with the
  eigenvectors.

```pycon
>>> D = 0.5 * (c.C - c.C.T)
>>> pc.eigvals_arnoldi(D, 2)
DenseVector([0.+131.97028064j, 0.-131.97028064j], dtype=complex_float64)
```

## See also

- [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]
- [[docs/functions/pycauset.eigh.md|pycauset.eigh]] and [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]]: the whole spectrum, or the top k
- [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]], [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]]
- [[guides/howto/Pauli-Jordan Spectrum|How to: the Pauli-Jordan spectrum]]
- [[guides/Causal Sets|Causal Sets]]: the causal matrix and sprinkling
- [[guides/Lazy Evaluation|Lazy Evaluation]]: which expressions stay over the bits
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]: the eigensolvers in general
- [[guides/Storage and Memory|Storage and Memory]]: file-backed matrices
