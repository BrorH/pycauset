---
title: PyCauset
---

<div class="pycauset-hero" markdown>

<div class="pycauset-hero__logos">

<img class="pycauset-hero__logo" src="docs/assets/logo/logo.png" alt="PyCauset logo">

<img class="pycauset-hero__text" src="docs/assets/logo/logo-text-colour.png" alt="PyCauset">

</div>

<h1 class="visually-hidden">PyCauset</h1>

**NumPy for causal sets, with a dedicated C++ engine optimized for causal sets**

[Get started](guides/Quickstart.md){ .md-button .md-button--primary }
[Guides](guides/index.md){ .md-button }
[API reference](docs/index.md){ .md-button }

</div>

## What PyCauset is

PyCauset is a Python library for causal sets and the massive matrices that describe them,
with an interface that follows NumPy. Causal sets are a model of discrete spacetime, and
working with them typically means handling very large data structures, where general-purpose
tools soon become infeasible in both memory and time. Many questions are formulated as linear
algebra on a causal set's causal matrix, a triangular binary matrix with a row and a column for every
event. PyCauset also implements the physics around them, such as sprinkling into different
spacetimes.

PyCauset is built for:

- **Matrices larger than memory.** A matrix too large for RAM is kept in a file and read as it
  is needed, with the same code as for a small one, and matrices that fit in memory are still
  blazing fast. Causal matrices with 10<sup>14</sup> elements are within reach: the only limits
  are how much storage and time you have.
- **Smart, optimized storage.** A causal matrix is just bits, so a single bit on disk represents
  a causal relation, and since its lower triangle is trivial it is not stored at all: 62.5 GB for
  a million events, where NumPy would need 8 TB of floats. A transpose, negation or scaled copy
  (`C.T`, `-A`, `2 * A`) shares the original's storage instead of writing a new matrix. And a
  causal set need not be stored as a matrix at all: a sprinkled set keeps only its coordinates
  and reads its relations from them, so a million events take 16 MB instead of 62.5 GB.
- **Lazy and smart computation.** Underneath is an optimized C++ engine with its own thread pool,
  calling BLAS and LAPACK (OpenBLAS) for the heavy linear algebra. Work is only done when it is
  needed: a product is computed when it is used, a scaled matrix stays its original times a
  number, so `det(2.5 * A)` comes straight from `det(A)`, and results such as a determinant or
  inverse are kept, so they are not computed again for the same matrix.

## A first look

Scatter ("sprinkle") 500 events through a patch of two-dimensional flat spacetime and ask the
result some questions:

```pycon
>>> import pycauset as pc
>>> st = pc.spacetime.MinkowskiDiamond(2)  # 2 dimensions: one of time, one of space
>>> c = st.sprinkle(500, seed=1)
>>> c
<CausalSet n=500 points in MinkowskiDiamond(dimension=2) seed=1>
>>> C = c.C                      # the causal matrix: C[i, j] = 1 when i precedes j
>>> C.sum()                      # related pairs
62047
>>> len(c.longest_chain())       # the longest sequence of events, each before the next
39
>>> len(c.interval(10, 450))     # events between event 10 and event 450
220
>>> (C @ C)[10, 450]             # the same count, as linear algebra
220
```

PyCauset also draws what it computes. [`pc.plot`](docs/functions/pycauset.plot.md) shows a
causal set's links as an interactive figure:

```pycon
>>> fig = pc.plot(st.sprinkle(80, seed=7))
```

![Hasse diagram of an 80-event sprinkle](docs/assets/gallery/diamond_hasse.png){ width="60%" style="display: block; margin: 0 auto" }

Nothing here is special to causal sets. PyCauset works and behaves like the NumPy you are used
to: you create matrices as you would arrays, and the same functions work on any of them.

```pycon
>>> A = pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])     # like np.array
>>> pc.solve(A, pc.vector([1.0, 2.0]))
DenseVector([0.1, 0.6], dtype=float64)
>>> pc.det(A)
10.0
```

## Making a causal set

There are three main ways: sprinkle one into a spacetime, give its causal matrix, or write it as
a poset string.

```pycon
>>> s = pc.spacetime.MinkowskiDiamond(4).sprinkle(1000, seed=1)   # sprinkled
>>> m = pc.causet([[0, 1, 1],                                     # a causal matrix:
...                [0, 0, 1],                                     # 0 < 1 < 2
...                [0, 0, 0]])
>>> p = pc.causet("a < b, b < c, a < d")                         # a poset as a string
>>> p.labels.tolist()
['a', 'b', 'c', 'd']
```

Or draw one: the [causal set builder](builder/) lets you create and play with causal sets
interactively in the browser, with nothing to install, and
[`pc.build()`](docs/functions/pycauset.build.md) opens the same builder from Python and returns
the set you draw.

## How it is built

Underneath is a C++ engine that calls the same BLAS and LAPACK as NumPy, but is dedicated to
causal sets. NumPy is a broad package for almost any kind of linear algebra; causal set
mathematics has a narrower scope, so PyCauset can be optimized for it directly and is faster
than NumPy in many places. And where NumPy fails because a matrix is too big, PyCauset spills
to disk and the calculation carries on.
[[guides/Performance Guide|The Performance Guide]] has the timings against NumPy, and
[[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]] a million-event run.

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
    - [[internals/Architecture|The engine map]]: every component and how they fit
    - [[internals/Compute Architecture|Compute Architecture]]
    - [[internals/Out of Core|Out of Core]]
    - [[internals/Memory and Data|Memory and Data]]

</div>

## Citation

If you use PyCauset in your research, please cite the repository:
[https://github.com/BrorH/pycauset](https://github.com/BrorH/pycauset)
