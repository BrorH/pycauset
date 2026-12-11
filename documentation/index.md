---
title: PyCauset
---

<div class="pycauset-hero" markdown>

<div class="pycauset-hero__logos">

<img class="pycauset-hero__logo" src="docs/assets/logo/logo.png" alt="PyCauset logo">

<img class="pycauset-hero__text" src="docs/assets/logo/logo-text-colour.png" alt="PyCauset">

</div>

<h1 class="visually-hidden">PyCauset</h1>

**NumPy for causal sets: a linear-algebra engine whose matrices know their structure**

[Get started](guides/Quickstart.md){ .md-button .md-button--primary }
[Guides](guides/index.md){ .md-button }
[API reference](docs/index.md){ .md-button }

</div>

## What PyCauset is

A causal set is a discrete model of spacetime: a set of events and the order "x can influence
y". Its physics is linear algebra on the causal matrix, the n x n matrix of that order: path
counts are its powers, the propagators are its inverses and closures, the field theory lives in
the spectrum of the Pauli-Jordan matrix built from it. The sets worth studying have hundreds of
thousands to millions of elements, and at that size a dense matrix no longer fits in any
computer's memory.

PyCauset is a general linear-algebra engine, written in C++ with NumPy's interface, built so
those matrices do fit. You write `C @ C`, `pc.solve(A, b)` or `pc.eigvalsh(H)` as you would in
NumPy, with NumPy's dtypes and results. Underneath, each matrix stores only what its structure
needs, lives in RAM or in a file as its size requires, and computes only what is read.

```python
import pycauset as pc
import numpy as np

c = pc.causet(n=20_000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
C = c.C                                   # 20,000 x 20,000 bits: 25 MB (NumPy bool: 400 MB)
print(type(C).__name__, C.dtype)          # TriangularMatrix bool
print(round(c.myrheim_meyer_dimension(), 2))   # 3.99: the dimension, from the order alone
print(len(c.longest_chain()))             # 24: the longest causal chain

sizes = C @ C                             # interval sizes, counted on the packed bits
print(sizes.dtype, sizes[0, 19_999])      # int16 14868
iD = c.pauli_jordan()                     # a view over the bits, never a dense matrix
print(np.round(np.asarray(pc.eigvalsh(iD, k=4)), 1))   # [ 5826.7 -5826.7  3264.8 -3264.8]

A = pc.matrix(np.random.default_rng(0).standard_normal((2000, 2000)))
x = pc.solve(A, pc.ones(2000))            # LAPACK, as np.linalg.solve
```

The whole block runs in about a second on a 10-core Windows PC.

## Four ideas

**Structure is the class.** A causal matrix is a bit-packed strictly upper triangular matrix,
not a dense array of zeros and ones. Symmetric, antisymmetric, Hermitian, triangular, diagonal
and identity matrices are classes of their own that store what they need and keep their
structure through operations. That is why PyCauset holds a causal set of 1,000,000 elements in
62.5 GB of bits, where NumPy would need 1 TB as `bool` and 8 TB as float64.

![Memory of an n-element causal matrix: NumPy float64, NumPy bool and PyCauset's bits, against n, with the 32 GB of RAM of the benchmark PC and the 1,000,000-element run marked](docs/assets/figures/causal_matrix_memory.png)

**Bigger than RAM is normal.** A matrix lives in RAM or in a memory-mapped file, chosen when it
is made, and every operation works on either. Long passes stream through the file, show their
progress, stop on Ctrl-C and leave the machine usable. On a 32 GB PC, a 1,000,000-element
causal set sprinkles in 3 to 4 minutes, and its relation count, longest chain and layers take
under half a minute each, read from the file (BENCHMARKS.md, "Bigger than RAM").

**Lazy where it pays.** Products, scalings, transposes and closures such as `C + C.T` are views
or recipes, computed when a value is needed. `(A @ B) @ v` becomes two matrix-vector products,
and the Pauli-Jordan matrix of a causal set is read from its bits instead of being stored. Time
moves with it: the save that "takes forever" is usually the product you asked for earlier.

**NumPy is the reference.** Same names, dtypes and promotion where possible, and every
operation is checked against NumPy in every dtype, structure and view. The few deliberate
differences (integers widen instead of wrapping; views never share writes; a `bool` product
counts paths) are listed in [[guides/Differences from NumPy|Differences from NumPy]].

## What is in this release

- **The engine.** Dense and structured matrices in 15 dtypes; element-wise arithmetic,
  comparisons and bitwise operations; products; `solve`, `inv`, `lstsq`, `pinv`; LU, QR,
  Cholesky and SVD; determinants, norms, rank and condition numbers; full eigendecompositions
  through LAPACK, and the top-k eigenpairs of matrices larger than RAM through a block Krylov
  solver. See [[guides/Linear Algebra Operations|Linear Algebra Operations]].
- **Storage.** RAM and memory-mapped files, `.pycauset` files that keep class, dtype, view and
  derived values, NumPy's `.npy` and `.npz`. See [[guides/Storage and Memory|Storage and Memory]].
- **Causal sets.** Sprinkling into the Minkowski diamond of any dimension, causal sets from a
  causal matrix, synthetic orders, the order methods (links, chains, layers, intervals, the
  Myrheim-Meyer dimension), the Pauli-Jordan matrix and its spectrum, and plots. See
  [[guides/Causal Sets|Causal Sets]] and [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]].

CPU only, on 64-bit Windows and Linux. Fields and actions on causal sets, other spacetimes and
GPU support come in later releases ([[project/Roadmap|Roadmap]]).

## Where to go next

<div class="grid cards" markdown>

-   **Learn**

    ---

    - [[guides/Installation|Installation]]
    - [[guides/Quickstart|Quickstart]]: ten minutes, all four ideas
    - [[guides/User Guide|User Guide]]: how PyCauset thinks
    - [[guides/howto/index|How-to recipes]]: one task, one page

-   **Use**

    ---

    - [[guides/Causal Sets|Causal Sets]]
    - [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]
    - [[guides/Linear Algebra Operations|Linear Algebra]]
    - [[guides/Lazy Evaluation|Lazy Evaluation]]
    - [[guides/Storage and Memory|Bigger than RAM]]

-   **Look up**

    ---

    - [[docs/index|API Reference]]: every function by topic
    - [[docs/classes/index|Classes]]: the structure classes
    - [[guides/Differences from NumPy|Differences from NumPy]]

-   **Look inside**

    ---

    - [[project/Philosophy|Philosophy]]
    - [[internals/Compute Architecture|Compute Architecture]]
    - [[internals/Out of Core|Out of Core]]
    - [[internals/Memory and Data|Memory and Data]]

</div>

## Citation

If you use PyCauset in your research, please cite the repository:
[https://github.com/BrorH/pycauset](https://github.com/BrorH/pycauset)
