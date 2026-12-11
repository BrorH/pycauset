<div align="center">
  <img src="https://raw.githubusercontent.com/BrorH/pycauset/main/documentation/docs/assets/logo/logo.png" width="150" alt="PyCauset Logo" style="vertical-align: middle; margin-right: 20px;">
  <img src="https://raw.githubusercontent.com/BrorH/pycauset/main/documentation/docs/assets/logo/logo-text-colour.png" width="300" alt="PyCauset Text" style="vertical-align: middle;">

  <br><br>

[![Documentation](https://img.shields.io/badge/docs-live-blue)](https://brorh.github.io/pycauset/)
[![PyPI version](https://badge.fury.io/py/pycauset.svg)](https://badge.fury.io/py/pycauset)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

## NumPy for causal sets

[Causal set theory](https://en.wikipedia.org/wiki/Causal_sets) models spacetime as a discrete
set of events ordered by causality. Most of what one computes about a causal set (path counts,
interval sizes, propagators, the Pauli-Jordan spectrum) is linear algebra on its causal matrix.

PyCauset is a linear-algebra engine written in C++ with an interface that follows NumPy. It
works the same on a set of ten elements or of a million; what changes with size is how the
matrices are stored:

- **Structure is the class.** A causal matrix is stored as bits, one per pair, in one triangle.
  Symmetric, triangular, diagonal, Hermitian and identity matrices store what they need and
  keep their structure through operations. A 1,000,000-element causal set is 62.5 GB of bits,
  where NumPy needs 8 TB of float64.
- **Bigger than RAM is normal.** Matrices live in RAM or in memory-mapped files, chosen
  automatically; long operations stream through the files, show progress and stop on Ctrl-C.
- **Lazy where it pays.** Products, scalings, transposes and closures are computed when a
  value is needed, which saves whole passes over the data.
- **NumPy is the reference.** Same names, dtypes and results, checked against NumPy in every
  dtype, structure and view; the few deliberate differences are
  [listed](https://brorh.github.io/pycauset/guides/Differences%20from%20NumPy/).

## A taste

```python
import pycauset as pc   # import PyCauset before NumPy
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

About a second on a 10-core Windows PC.

## What it does

- **Linear algebra.** 15 dtypes (bool as bits, signed and unsigned integers, float16/32/64,
  three complex types), dense and structured matrices, element-wise arithmetic, comparisons
  and bitwise operations, products, `solve`, `inv`, `lstsq`, `pinv`, LU, QR, Cholesky, SVD,
  determinants, norms, full eigendecompositions through LAPACK, and the top-k eigenpairs of
  matrices larger than RAM.
- **Causal sets.** Sprinkling into the Minkowski diamond of any dimension, causal sets from a
  matrix, synthetic orders, links, chains, layers, intervals, the Myrheim-Meyer dimension, the
  Pauli-Jordan matrix and its spectrum, and Plotly plots of all of it.
- **Speed.** At 2,000 to 20,000 elements on a 10-core Windows PC, sprinkling, links, path
  counts, longest chains and layers run 12 to 530 times faster than the best NumPy route, and
  the 10 largest Pauli-Jordan eigenpairs 1.8 to 19 times faster than SciPy's `eigsh`. Dense
  linear algebra uses the same OpenBLAS and LAPACK as NumPy and runs at about its speed.
- **Scale.** On a 32 GB PC, a 1,000,000-element causal set (a 62.5 GB causal matrix) sprinkles
  in 3 to 4 minutes, its relation count, longest chain and layers take under half a minute
  each, and its 10 largest Pauli-Jordan eigenvalues about 6 minutes.

Every number above comes from [BENCHMARKS.md](BENCHMARKS.md), with its machine, date and
command.

## Installation

```bash
pip install pycauset
```

Python 3.10 or later, NumPy 2 and Plotly (installed with it), on 64-bit Linux or Windows
(macOS is not supported in this release). From source:

```bash
git clone https://github.com/BrorH/pycauset.git
cd pycauset
pip install .
```

## Documentation

[brorh.github.io/pycauset](https://brorh.github.io/pycauset/): the
[Quickstart](https://brorh.github.io/pycauset/guides/Quickstart/), the
[User Guide](https://brorh.github.io/pycauset/guides/User%20Guide/), how-to recipes, the API
reference and the roadmap.

## Status

Pre-alpha: no backwards compatibility between versions. Release 1 is the linear-algebra engine
with the causal-set basics, CPU only. GPU support, fields and actions, and more spacetimes come
in later releases ([Roadmap](https://brorh.github.io/pycauset/project/Roadmap/)).

## License

[MIT](https://opensource.org/licenses/MIT). If you use PyCauset in your research, please cite
[the repository](https://github.com/BrorH/pycauset).

Questions and ideas: bror dot hjemgaard at gmail dot com

This repository contains AI-generated code.
