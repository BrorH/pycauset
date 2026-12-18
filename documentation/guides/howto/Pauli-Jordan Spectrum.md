# Compute the Pauli-Jordan spectrum of a large causal set

**Task:** the largest eigenvalues (and eigenvectors) of the Pauli-Jordan matrix iΔ of a causal
set with tens of thousands of elements or more. iΔ describes a free quantum field on the set,
and its largest eigenpairs are what the field's vacuum state is built from
([[guides/Pauli-Jordan|The Pauli-Jordan Matrix]] explains the physics).

## The matrix

[`c.pauli_jordan()`](../../docs/functions/pycauset.pauli_jordan.md) returns iΔ. For a set
sprinkled into the 2D diamond it is `0.5j * (C - C.T)`, where `C` is the causal matrix: `0.5j`
where one event comes before another, `-0.5j` at the mirrored entry, 0 elsewhere:

```pycon
>>> import pycauset as pc
>>> c4 = pc.spacetime.MinkowskiDiamond(2).sprinkle(4, seed=3)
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
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(20000, seed=1)
>>> iD = c.pauli_jordan()
>>> pc.eigvalsh(iD, k=10)
DenseVector([ 4277.38818158, -4277.38818158,  1598.90557949,
             -1598.90557949,  1086.61159735, -1086.61159735,
               794.80027802,  -794.80027802,   635.86263842,
              -635.86263842], dtype=float64)
```

The eigenvalues of iΔ come in pairs ±λ (iΔ is `i` times a real antisymmetric matrix), so
`k=10` gives five pairs, the positive one of each pair first.

## With eigenvectors

The Sorkin-Johnston two-point function is built from the positive part of iΔ, the sum of
λ v v† over the positive eigenvalues λ and their eigenvectors v.
[`pc.eigh`](../../docs/functions/pycauset.eigh.md) with `k` returns both. The columns of `V` are
the eigenvectors, in the order of `w`:

```pycon
>>> iD3 = pc.spacetime.MinkowskiDiamond(2).sprinkle(3000, seed=1).pauli_jordan()
>>> w, V = pc.eigh(iD3, k=4)
>>> V.shape
(3000, 4)
```

## In 4 dimensions

The call is the same for a 4D sprinkle; only the matrix behind it differs. In 4D iΔ is built from
the links
([`c.links()`](../../docs/classes/spacetime/pycauset.CausalSet.md#links), a matrix `L`) and the
sprinkling density ρ
([`c.density`](../../docs/classes/spacetime/pycauset.CausalSet.md#properties)):

$$i\Delta = i\,a\,(L - L^T), \qquad a = \frac{\sqrt{\rho}}{2\pi\sqrt{6}}.$$


```pycon
>>> c4 = pc.spacetime.MinkowskiDiamond(4).sprinkle(4000, seed=3)
>>> pc.eigvalsh(c4.pauli_jordan(), k=4)
DenseVector([ 1100.66069894, -1100.66069894,   609.25834309,
              -609.25834309], dtype=float64)
```

A set built from a causal matrix of your own was not sprinkled, so it has no dimension or
density to read: pass them, as in [`pc.causet(M).pauli_jordan(d=4, density=rho)`](../../docs/functions/pycauset.causet.md), with `rho`
the density your order stands for.

## Checking against the whole spectrum

Without `k`, [`pc.eigvalsh`](../../docs/functions/pycauset.eigvalsh.md) computes every eigenvalue, in ascending order. For a set small
enough for that, the top `k` are the ends of the full spectrum:

```pycon
>>> iDs = pc.spacetime.MinkowskiDiamond(2).sprinkle(1000, seed=1).pauli_jordan()
>>> pc.eigvalsh(iDs)[-3:]
DenseVector([ 53.86727782,  80.90283088, 210.07257127], dtype=float64)
>>> pc.eigvalsh(iDs, k=6)
DenseVector([ 210.07257127, -210.07257127,   80.90283088,  -80.90283088,
               53.86727782,  -53.86727782], dtype=float64)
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

The figure shows time (left) and memory (right) as n grows. On a 10-core PC with 32 GB of RAM,
the 10 largest eigenvalues of a 2D set of 300,000 events took 75 s, and of a million events,
whose causal matrix is a 62.5 GB file, 344 s
([[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]). The dense matrix would
need 16 n² bytes, 16 TB at that size.

## See also

- [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]],
  [[docs/functions/pycauset.eigvalsh.md|pycauset.eigvalsh]],
  [[docs/functions/pycauset.eigh.md|pycauset.eigh]]
- [[docs/functions/pycauset.eigvals_arnoldi.md|pycauset.eigvals_arnoldi]],
  [[docs/functions/pycauset.eigvals_skew.md|pycauset.eigvals_skew]]
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]
- [[guides/howto/Eigenvalues|Get the eigenvalues of a matrix]]
- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]
