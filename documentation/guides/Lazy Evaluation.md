# Lazy evaluation

Some operations return their result without computing every element. The result is an
ordinary matrix of the usual class and dtype; the elements are computed when they are read,
usually inside another operation that reads them anyway. You never have to change your code:
laziness only changes speed and memory.

## What is lazy

| expression | cost | stored |
|---|---|---|
| `k * A`, `-A` (every dtype but bool, every matrix structure and vectors; `-A` of an unsigned matrix first copies it into the next wider signed dtype), `A / k` for `k` a power of two (float dtypes: an integer quotient is computed as float64, a complex one as NumPy divides) | O(1) | the factor `k`; `A`'s storage is shared |
| `A.T`, `A.H`, `A.conj()`, slices `A[i:j, k:l]` | O(1) | a view of `A`'s storage |
| `k * C`, `C / k` for a causal matrix `C` (an integer result in the smallest dtype that holds it, or float64: `2 * C` is int8, `300 * C` int16, `0.5 * C` and `C / 3` float64), and real multiples and quotients of them | O(1) | nothing: computed from `C`'s bits |
| `K - K.T` for `K = k * C` (with `K = 0.5 * C`: the retarded minus the advanced propagator). `K` must be one object: `0.5 * C - (0.5 * C).T` builds two and is computed densely | O(1) | nothing: computed from `C`'s bits |
| `C + c*I`, `C - c*I`, `c*I - C` (`I - C`, whose inverse counts chains) | O(1) | nothing: `C`'s bits and the diagonal value |
| `C + C.T`, `C - C.T` for a causal matrix `C`, and real or complex multiples and quotients of them (`2 * (C + C.T)`, `0.5 * (C - C.T)`, `(C + C.T) / 3`, `0.5j * (C - C.T)`) | O(1) | nothing: computed from `C`'s bits |
| `A + A.T`, `A - A.T` (a whole matrix, not a slice; the storage-tier dtypes, unsigned integers, float16 and complex_float16, are computed densely) | one pass | the packed symmetric / antisymmetric result (half the memory) |
| `A @ B` for float32 / float64 / complex64 / complex128 dense matrices, and the path count `C @ C` of a causal matrix (either: a result of at least 16 x 16 and 65,536 elements; smaller products are computed at once) | O(1) until read | nothing: `A` and `B` are kept until the product is first read |

`0.5 * (C - C.T)` (the Pauli-Jordan function of a 2D causal set) is a float64
`AntiSymmetricMatrix` that keeps only `C`'s bits: 1/64 of the memory of the packed float64
result, and its products with a real vector (so `eigvals_arnoldi` and `eig(D, k=...)`) read the bits. (`eigvals_skew` and
`eig_skew` solve the full dense problem with LAPACK, which needs the n x n matrix in memory.)
The Pauli-Jordan operator `i a (C - C.T)` (`0.5j * (C - C.T)` in 2D) is a complex128
`AntiSymmetricMatrix` over `C`'s bits too (at n = 2,000: 0.26 MB, where the packed complex
result is 32 MB); its matrix-vector products use the bit kernel, one pass for a real vector, two
for a complex one. `eigvalsh` and `eigh` without `k` write the dense Hermitian matrix out
(LAPACK needs it); with `k` (`pc.eigvalsh(iD, k=10)`, the k eigenvalues of largest magnitude)
they read the bits through products only ([[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]).
Other scalar operations on `C + C.T` / `C - C.T` (`(C + C.T) + 1`) are computed into the packed
symmetric / antisymmetric result, the same class as computing `C - C.T` first. A complex multiple of a real symmetric or antisymmetric matrix keeps its
structure (it is complex symmetric / antisymmetric).

`A.is_lazy` says whether elements are computed when read: a factor, a transpose, conjugation, or
a closure such as `C + C.T`. A dense slice with step 1 shares `A`'s storage (O(1)), but its
elements are the stored ones, read in place, so `A[0:2, 0:2].is_lazy` is False.

An integer `k` times an integer matrix is a factor view in its dtype when the values fit it
(otherwise the result widens: PyCauset does not wrap, DType System §5.1). `k * A` that changes
the dtype is computed (`2.5 * A` of an int32 matrix is float64, `2 * B` of a dense bool matrix
is int8), except for a causal (bool triangular) matrix: `0.5 * C`, the retarded propagator of
a 2D causal set, is a float64 `TriangularMatrix` that keeps only `C`'s bits (1/64 of the memory)
and multiplies vectors through them. A factor that does not keep 0 at 0 (`C * inf`, `C / 0`)
is computed, as the result is not triangular.

`A / k` for other `k` is computed element by element: `A * (1/k)` is not the rounded quotient
(`49 / 49` would be `0.9999999999999999`), and division must give NumPy's values.

Chains fold: `2 * (3 * A)` stores one factor, 6. Products of a causal matrix `C`, `C.T`,
`C +- C.T` and their real multiples with a vector read the bits directly, so the iterative
eigensolvers (`eigvals_arnoldi`, and `eigh`, `eigvalsh`, `eig`, `eigvals` with `k`) never build
the full matrix. A float32 or complex vector takes
two float64 passes over the bits (its real and imaginary parts), rounded once to the result
dtype; a float32 vector with a factor that float32 does not hold (`0.1 * C`) rounds the matrix to
float32 first, which writes it out.

### Products

`P = A @ B` returns at once an ordinary `DenseMatrix` (or, for `C @ C`, the `TriangularMatrix` of
path counts, int8 / int16 / int32 by n). Its elements are computed by the first operation that
reads them, once, exactly as `A @ B` would have computed them; after that `P` is a stored matrix.
Some operations never need the elements:

* `P @ x` and `x @ P` for a vector `x` (float or complex result) are `A @ (B @ x)` and
  `(x @ A) @ B`: two matrix-vector products instead of an n x n x n product. A chain
  `A @ B @ C` of float or complex matrices is kept the same way, so `(A @ B @ C) @ x` is three
  matrix-vector products. A chain of causal matrices (`C @ C @ C`, path counts) is computed when
  it is formed (n = 20,000: 12 s): write `C @ (C @ (C @ v))` for its products with a vector.
* `P @ X` for a narrow `X` (a few columns) is `A @ (B @ X)` when that costs less.
* The same holds for views of a product and for products nested in a chain: `(2 * (A @ B)).T @ x`
  is `B.T @ (A.T @ (2 * x))`, at any depth. (An integer multiple of `C @ C`, `3 * (C @ C)`, is
  computed: its dtype depends on the exact largest count.)
* An element `P[i, j]` or a small window `P[a:b, c:d]` of an integer product (the path counts
  `(C @ C)[x, y]`, an interval's size) is row `i` of `A` against column `j` of `B`, the value
  the whole product holds (integer sums are exact in any order), and `P` stays lazy. After 64
  such element reads of the same product it is computed. A float product computes the whole
  product for its first read (a sum in another order can differ in the last bit).
* `pc.matrix_power(A, k) @ x` (float or complex `A`) is k matrix-vector products: the power is
  built from products, so it is kept the same way. (`matrix_power(C, k)` of a causal matrix is
  computed: its integer dtype depends on the exact counts.)
* `pc.sum(P)` is `A`'s column sums against `B`'s row sums; `pc.trace(P)` reads `A` against
  `B.T` (both O(n^2) instead of O(n^3)). `pc.sum(C @ C)`, the number of 2-chains of a causal
  set, is exact.

Floating-point results of these reordered forms can differ from computing `P` first in the
last digits (deterministically; integer results are exact). Errors that `A @ B` raises (shapes)
are raised at `A @ B`. Writing into `A` after `P = A @ B` does not change `P`. `P.is_lazy` is
True until the product is computed.

## Guarantees

* **Same values and type as computing immediately.** Integer results are exact and do not wrap
  (`int8` 100 times 3 is `int16` 300; value bounds, DType System §5.1). A lazily scaled
  float16 / float32 / complex64 matrix holds the product rounded to its dtype, by every route:
  an element read, a row, `max` / `min`, a comparison, a cast to a wider dtype and the export
  all give the value `A * 1.3` computed immediately would store.
* **Floating point:** a lazy factor is applied in double precision and chains fold into one
  factor, so results can differ from NumPy's step-by-step evaluation:
  * in the **last digit** (one ulp) for float16 / float32 / complex64 data: `A * 0.1` scales
    by the double 0.1 and rounds once, NumPy rounds 0.1 to float32 first (about a fifth of
    the elements differ by one ulp); a Python scalar the dtype cannot hold (rounded to inf or
    to 0) is NumPy's rounded value (`float32 [0, inf] * 1e-50` is `[0, nan]`);
  * chains fold only while every step stays in range: `(A * 1e10) * 1e-20` is `A * 1e-10`
    (one rounding instead of two), but when the view being scaled reads inf or a value below
    the normal range of its own dtype (`A * 1e10` of 1e300 reads inf; float32 `2 * M` of 3e38
    reads inf; a window `M[0:2, 0:1]` is read for this), or the folded factor itself would
    overflow or underflow (`(M * 1e300) * 1e10`), the view is written out first, as NumPy's
    steps: `(A * 1e10) * 1e-20` of 1e300 is inf, as in NumPy;
  * for a complex element with an infinite (or nan) component, `A * -1` is a negation
    (`-inf - 0j` for `inf + 0j`, as NumPy's `-A`; NumPy's `A * -1` gives `-inf + nan j`), and
    `A * 1` leaves the element as it is (NumPy's `(1 + inf j) * 1` is `nan + inf j`). Every
    other factor is NumPy's complex product;
  * a factor carried into a product (by the matrix or the vector: `(0.25 * D) @ v`,
    `X @ (0.5 * v)`, `int32 X @ (0.5 * B)`) is applied after the sum; where that sum leaves
    the result dtype's range on its own (`(0.25 * D) @ v` of 3e38 in float32: inf, or below
    the normal range), the product is taken again on the view's values, NumPy's.

  The folding is deterministic: the same program folds the same way on every run and
  machine. PyCauset's own kernels (element-wise operations, sums along any axis, norms, the
  packed matrix-vector products of symmetric and triangular classes) give the same bits whatever
  the thread count; products and decompositions that go to BLAS / LAPACK (a dense `@`, and a
  matrix `@` matrix of symmetric, Hermitian or triangular classes too, `solve`, `eigh`, `svd`,
  ...) can differ
  in the last bits between thread counts and CPUs, as NumPy's do. For NumPy's exact steps,
  `pc.materialize` the intermediate result.
* **No aliasing.** Writing into `A` never changes an earlier `B = 2 * A` or `A.T` (unlike
  NumPy, where `a.T` shares memory with `a`). Writing into a lazy result is allowed; it is
  stored at that point.
* **Saving** never makes a file depend on another file: a scaled, transposed or conjugated
  view is written as its source's data with the view's factor and flags; a matrix computed from
  a causal matrix's bits, and a product not read yet, are computed for the save.

## Inspecting and controlling it

```python
import pycauset as pc

C = pc.causal_matrix(100, seed=1)
D = C - C.T
assert D.is_lazy and D.dtype == "int8"    # computed from C's bits on read
E = pc.materialize(D)                    # same values, now stored
assert not E.is_lazy and E[3, 7] == D[3, 7]
```

`pycauset.materialize(A)` is only needed to trade memory for repeated-access speed (e.g.
before millions of single-element reads).
