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

PyCauset is a Python library for causal sets and the matrices that describe them. A causal set
is a set of events ordered by "x can influence y", and most of what one computes about it (path
counts, interval sizes, propagators, the Pauli-Jordan spectrum) is linear algebra on its n x n
causal matrix.

The library is a linear-algebra engine written in C++ with an interface that follows NumPy:
`pc.matrix`, `C @ C`, `pc.solve(A, b)`, `pc.eigvalsh(H)`, with NumPy's dtypes and results. The
difference is in how matrices are stored. A causal matrix is kept as bits in one triangle, a
symmetric matrix as one triangle, a diagonal matrix as its diagonal. A matrix too large for RAM
is kept in a file, and some results are computed only when you read them. The same code runs on
a set of ten elements or of a million.

Sprinkle a causal set, then ask it questions:

```python
import pycauset as pc

c = pc.causet(500, seed=1)          # 500 events sprinkled into a 2D Minkowski diamond
C = c.C                             # its causal matrix: C[i, j] = 1 when i precedes j

print(pc.sum(C))                    # 64054 relations
print(len(c.longest_chain()))       # 42 events in the longest chain
print(len(c.interval(10, 450)))     # 251 events between event 10 and event 450

paths = C @ C                       # paths[i, j] counts the events between i and j
print(paths[10, 450])               # 251, the same interval, for every pair at once

fig = c.plot_hasse()                # a Plotly figure: fig.show() draws it
```

![Hasse diagram of a sprinkled causal set](docs/assets/gallery/diamond_hasse.png)

It is a general linear-algebra library too, with NumPy's names:

```python
import numpy as np

A = pc.matrix(np.random.default_rng(0).standard_normal((500, 500)))
b = pc.ones(500)
x = pc.solve(A, b)
print(pc.norm(A @ x - b))           # 6e-12
```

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
