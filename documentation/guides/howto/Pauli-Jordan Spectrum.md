# Compute the Pauli-Jordan spectrum of a large causal set

**Task:** the largest eigenvalues (and eigenvectors) of the Pauli-Jordan matrix iΔ of a causal
set with tens of thousands of elements or more.

## The matrix

[`c.pauli_jordan()`](../../docs/functions/pycauset.pauli_jordan.md) returns iΔ. For a set
sprinkled into the 2D diamond it is `0.5j * (C - C.T)`, where `C` is the causal matrix. On a
set of four, entry `(0, 2)` is one half of `i` where `C[0, 2]` is 1, and the transposed entry
has the opposite sign:

```pycon
>>> import pycauset as pc
>>> c4 = pc.causet(4, seed=3)
>>> c4.C[0, 2]
True
>>> iD4 = c4.pauli_jordan()
>>> iD4[0, 2].imag
0.5
>>> iD4[2, 0].imag
-0.5
```

iΔ is not stored as a dense matrix: its entries are computed from the causal matrix when they
are read.

## The top of the spectrum

[`pc.eigvalsh`](../../docs/functions/pycauset.eigvalsh.md) with `k` returns the `k` eigenvalues
of largest magnitude. It reads iΔ only through products with vectors, so the dense matrix is
never formed:

```pycon
>>> c = pc.causet(20000, seed=1)
>>> iD = c.pauli_jordan()
>>> pc.eigvalsh(iD, k=10)
DenseVector([ 4254.92237263, -4254.92237263,  1597.91248851,
             -1597.91248851,  1088.27235126, -1088.27235126,
               796.940088  ,  -796.940088  ,   645.39268088,
              -645.39268088], dtype=float64)
```

The eigenvalues of iΔ come in pairs ±λ (iΔ is `i` times a real antisymmetric matrix), so
`k=10` gives five pairs, the positive one of each pair first.

## With eigenvectors

The Sorkin-Johnston two-point function is built from the positive part of iΔ, the sum of
λ v v† over the positive eigenvalues λ and their eigenvectors v.
[`pc.eigh`](../../docs/functions/pycauset.eigh.md) with `k` returns both. The columns of `V` are
the eigenvectors, in the order of `w`, and each satisfies iΔ v = λ v, which a product shows:

```pycon
>>> import numpy as np
>>> iD3 = pc.causet(3000, seed=1).pauli_jordan()
>>> w, V = pc.eigh(iD3, k=4)
>>> V.shape
(3000, 4)
>>> R = np.asarray(iD3.dot(V)) - np.asarray(V) * np.asarray(w)
>>> bool(abs(R).max() < 1e-3 * abs(np.asarray(w)).max())
True
```

## In 4 dimensions

In 4D the retarded propagator is built from the links
([`c.links()`](../../docs/classes/spacetime/pycauset.CausalSet.md#links), a matrix `L`) and the
sprinkling density ρ
([`c.density`](../../docs/classes/spacetime/pycauset.CausalSet.md#properties)):

$$i\Delta = i\,a\,(L - L^T), \qquad a = \frac{\sqrt{\rho}}{2\pi\sqrt{6}}.$$

The call is the same:

```pycon
>>> c4 = pc.causet(4000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=3)
>>> pc.eigvalsh(c4.pauli_jordan(), k=4)
DenseVector([ 1085.70530775, -1085.70530775,   606.51702283,
              -606.51702283], dtype=float64)
```

A set built from a causal matrix has no density, so give it to the method:
`pc.causet(M).pauli_jordan(d=4, density=rho)`.

## Checking against the whole spectrum

Without `k`, [`pc.eigvalsh`](../../docs/functions/pycauset.eigvalsh.md) computes every eigenvalue, in ascending order. For a set small
enough for that, the top `k` are the ends of the full spectrum:

```pycon
>>> iDs = pc.causet(1000, seed=1).pauli_jordan()
>>> pc.eigvalsh(iDs)[-3:]
DenseVector([ 54.06545569,  79.97894038, 213.97683147], dtype=float64)
>>> pc.eigvalsh(iDs, k=6)
DenseVector([ 213.97683147, -213.97683147,   79.97894038,  -79.97894038,
               54.06545569,  -54.06545569], dtype=float64)
```

The two routes differ in what they trade:

- Without `k`, iΔ is written out densely, which takes about 16 n² bytes plus working space.
- With `k`, only the causal bits are read, and `tol` sets the accuracy of every returned pair
  (1e-6 relative by default).

!!! warning "Regular orders"
    With `k`, an eigenvalue that is repeated exactly can come back fewer times than it occurs,
    with no error. A regular order such as a lattice has such eigenvalues, so use the full
    spectrum for one ([[guides/howto/Eigenvalues|Get the eigenvalues of a matrix]] explains).

## How far it goes

![Time and memory of the Pauli-Jordan top 10 as n grows](../../docs/assets/figures/howto_pj_scaling.png)

On the left, the time to sprinkle a 2D set and to get its 10 largest eigenvalues, in RAM on a
10-core Windows PC with 32 GB of RAM, together with the out-of-core run at n = 10^6 (a 62.5 GB
file, 344 s) from
[BENCHMARKS.md](https://github.com/BrorH/pycauset/blob/main/BENCHMARKS.md). On the right,
memory: the dense complex matrix needs 16 n² bytes and the bits need n²/16, so the bits fit in
RAM to a much larger n, and past that they are simply a file
([[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]).

## See also

- [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]],
  [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]],
  [[docs/functions/pycauset.eigh.md|pycauset.eigh]]
- [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]],
  [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]
- [[guides/howto/Eigenvalues|Get the eigenvalues of a matrix]]
- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]
