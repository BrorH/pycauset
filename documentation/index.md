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
is a set of events ordered by "x can influence y". Causal set theory takes such sets as a
discrete model of spacetime, and studies them by making them, usually by scattering events at
random through a region of spacetime, and measuring them: how many events lie between two
others, how long the longest chain of events is, what dimension the order looks like, how a
quantum field propagates on it.

Most of these measurements are linear algebra on the set's causal matrix. PyCauset gives you
the causal sets and that linear algebra in one place, with an interface that follows NumPy.

## A first look

Scatter ("sprinkle") 500 events through a patch of two-dimensional flat spacetime and ask the
result some questions:

```pycon
>>> import pycauset as pc
>>> c = pc.causet(500, seed=1)
>>> c
<CausalSet n=500 spacetime=MinkowskiDiamond(dimension=2) seed=1>
>>> C = c.C                      # the causal matrix: C[i, j] = 1 when i precedes j
>>> C.sum()                      # related pairs
64054
>>> len(c.longest_chain())       # the longest sequence of events, each before the next
42
>>> len(c.interval(10, 450))     # events between event 10 and event 450
251
```

The same interval, and every other one, comes out of a matrix product: the entries of `C.dot(C)`
count the events between each pair.

```pycon
>>> paths = C.dot(C)
>>> paths[10, 450]
251
```

![Hasse diagram of a sprinkled causal set](docs/assets/gallery/diamond_hasse.png)

Nothing here is special to causal sets. The matrices are ordinary PyCauset matrices, and the
library is a general linear-algebra library:

```pycon
>>> A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])
>>> pc.solve(A, pc.vector([1.0, 2.0]))
DenseVector([0.1, 0.6], dtype=float64)
>>> pc.det(A)
10.0
```

## How it is built

A causal matrix is mostly structure: it is zero on and below the diagonal, and every entry above
it is a single bit. PyCauset stores it that way, as bits in one triangle, so for a million
events it takes 62.5 GB where an array of floats would take 8 TB. The same idea runs through
the whole library: a symmetric matrix keeps one triangle, a diagonal matrix its diagonal, and
an operation on them returns a matrix that keeps the structure where it can.

A matrix that does not fit in memory is kept in a file and read as it is needed, with no change
to your code. Underneath is a C++ engine using the same BLAS and LAPACK as NumPy, whose results
it matches.

## Where to go next

<div class="grid cards" markdown>

-   **Learn**

    ---

    - [[guides/Installation|Installation]]
    - [[guides/Quickstart|Quickstart]]: a first tour
    - [[guides/User Guide|User Guide]]: how PyCauset thinks
    - [[guides/howto/index|How-to recipes]]: one task, one page
    - [[guides/Differences from NumPy|Differences from NumPy]]

-   **Use**

    ---

    - [[guides/Causal Sets|Causal Sets]]
    - [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]
    - [[guides/Linear Algebra Operations|Linear Algebra]]
    - [[guides/Lazy Evaluation|Lazy Evaluation]]
    - [[guides/Storage and Memory|Storage and Memory]]

-   **Look up**

    ---

    - [[docs/index|API Reference]]: every function by topic
    - [[docs/classes/index|Classes]]: the structure classes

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
