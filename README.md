<div align="center">
  <img src="https://raw.githubusercontent.com/BrorH/pycauset/main/documentation/docs/assets/logo/logo.png" width="150" alt="PyCauset Logo" style="vertical-align: middle; margin-right: 20px;">
  <img src="https://raw.githubusercontent.com/BrorH/pycauset/main/documentation/docs/assets/logo/logo-text-colour.png" width="300" alt="PyCauset Text" style="vertical-align: middle;">

  <br><br>

[![Documentation](https://img.shields.io/badge/docs-live-blue)](https://brorh.github.io/pycauset/)
[![PyPI version](https://badge.fury.io/py/pycauset.svg)](https://badge.fury.io/py/pycauset)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

## **NumPy for causal sets.**

[Causal set theory](https://en.wikipedia.org/wiki/Causal_sets) is a discrete proposal for [quantum gravity](https://en.wikipedia.org/wiki/Quantum_gravity). Its objects are large matrices: causal matrices, their powers and closures, propagators. PyCauset is the matrix engine for them.

If you know [NumPy](https://numpy.org/), PyCauset will feel familiar: the same operators, broadcasting and linear-algebra conventions, with NumPy as the reference every operation is tested against, and a short list of deliberate differences (below). Underneath is a C++ core built for causal-set matrices: causal matrices stored one bit per element, matrix classes that know their structure (triangular, symmetric, diagonal, ...) and skip the work it makes unnecessary, and storage that moves to disk when RAM runs out.

Read the [documentation](https://brorh.github.io/pycauset/).

## Quick start

```python
import pycauset as pc   # import PyCauset before NumPy (they use separate BLAS thread pools)
import numpy as np

C = pc.causal_matrix(np.triu(np.ones((1000, 1000), dtype=bool), 1))   # a 1000-element chain, 1 bit per entry
paths = C @ C                      # 2-step path counts on the bits (int16: the smallest type that holds them)
R = C + C.T                        # comparability matrix: a lazy view, no memory until read

c = pc.causet(n=2000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)   # sprinkle a 4D diamond
c.myrheim_meyer_dimension()        # about 4, read off the order alone
len(c.longest_chain())             # the height of the order

A = pc.matrix(np.random.default_rng(0).standard_normal((500, 500)))
x = pc.solve(A, pc.vector(np.ones(500)))    # like np.linalg.solve
w = pc.eigvalsh(A + A.T)                    # LAPACK, NumPy's dtypes and conventions
```

## Features

- **NumPy-like, with deliberate differences.** Same shapes, operators, broadcasting and linear-algebra conventions; mix PyCauset matrices with NumPy arrays freely. Every operation, in every dtype, structure and view, is compared with NumPy (the operation atlas: about 70,000 combinations, none wrong). Where PyCauset differs, it is on purpose ([Differences from NumPy](https://brorh.github.io/pycauset/guides/Differences%20from%20NumPy/), which also lists what NumPy has and PyCauset does not yet):
  - Integer arithmetic never wraps. A result dtype widens when the values need it (`int8` 100 + 100 is `int16` 200, while 1 + 1 stays `int8`) and past 64 bits PyCauset raises `OverflowError`, so result dtypes can depend on the values: `C @ C` of a causal matrix is `int8`, `int16` or `int32` by its size.
  - `bool` `+`, `-` and `@` count (`True + True` is 2: `C @ C` counts paths, without a warning); Python integers default to `int32`; `float32` with `float64` stays `float32` (with a warning).
  - The empty part of a triangular or diagonal matrix stays 0 when scaled by `inf` or `nan`.
  - Results never share writes with their operands: `pc.diagonal(A)` is a copy and writing into `A` does not change an earlier `A.T` (NumPy's are views of the same memory).
  - Matrices and vectors only: no arrays beyond 2-D and no `reshape`, NumPy's ufuncs (`np.sin(M)`) do not apply, and PyCauset must be imported before NumPy.
  - Booleans (causal matrices included) print as `1` / `0`, not `True` / `False`.
- **Bit-packed causal matrices.** One bit per relation (8x less than bytes); products, sums and closures run on the packed words.
- **Structure-aware.** Triangular, symmetric, antisymmetric, Hermitian, diagonal and identity matrices store only what they need, and operations keep the structure when the result has it.
- **Bigger than RAM.** Matrices above a memory threshold live in memory-mapped files; operations run on the files; results that do not fit in RAM go to files too. On a 32 GB Windows machine (10-core i9-10850K, NVMe drive), a causal set of 1,000,000 elements (a 62.5 GB causal matrix) sprinkles in about 4 minutes; its relation count, future sizes, longest chain and layers take 18-23 s each with under 1.3 GB of process memory (Windows reads such files with direct reads at the disk's speed; Linux reads them through the mapping); its 10 largest Pauli-Jordan eigenvalues take about 6 minutes (15 passes over the file; the solver adds about 1 GB of vectors). The 10 largest eigenpairs of a 300,000-element set stored in a file take 78 s ([BENCHMARKS.md](https://github.com/BrorH/pycauset/blob/main/BENCHMARKS.md)).
- **Fast where causal-set work needs it.** At 2,000-20,000 elements on the 10-core Windows machine, sprinkling, links, path counts, longest chains and layers run 12-530x faster than the best NumPy route, building and multiplying the Pauli-Jordan matrix 2-1,600x, and its 10 largest eigenpairs 1.8-19x faster than SciPy's `eigsh`. On a 4-core Linux VM whose CPU has AVX-512 the order operations run 8-330x faster, and the Pauli-Jordan matrix-vector product at n = 1,000 is slower than NumPy's (0.4-0.7x; 2.7x faster from n = 3,000) ([BENCHMARKS.md](https://github.com/BrorH/pycauset/blob/main/BENCHMARKS.md)). Dense linear algebra uses the same OpenBLAS / LAPACK as NumPy and runs at about its speed, full Pauli-Jordan eigendecompositions included (complex128 on the Linux VM: 0.85-1.02x). Over the main dtypes (bool, signed integers, float32 / float64, complex64 / complex128) every operation's median is at least 0.9x NumPy's speed; single dtype and structure combinations are slower, mostly complex and packed products and factorizations at 0.5-0.9x ([the timing tables](https://github.com/BrorH/pycauset/blob/main/review/atlas/TIMING.md)).

- **Causal sets.** Sprinkle into the Minkowski diamond in any dimension, or make a causal set from a causal matrix (`pc.causet(C)`); read links, chains, layers and intervals off the order, estimate the dimension, build synthetic orders, or build the Pauli-Jordan matrix (`pc.pauli_jordan`). Plot causal sets with Plotly (`pc.plot`, `pc.plot_hasse`, `pc.plot_embedding`). Fields and the wider spacetime library are not in this release.

## Installation

```bash
pip install pycauset
```

Requirements: Python 3.10+, NumPy 2 and plotly (installed with it), on 64-bit Linux or Windows.
Pre-compiled wheels for Windows and Linux (macOS is not supported in this release). From source:

```bash
git clone https://github.com/BrorH/pycauset.git
cd pycauset
pip install .
```

### Debug mode

Set `pycauset.debug_mode = True` (default `False`) to print diagnostics to stderr, each line
prefixed `[pycauset]`: the functions `pc.matmul`, `pc.inv`, `pc.solve`, `pc.save` and `pc.load`
with their operands (shape, dtype, RAM or file) and their wall time, and changes to the storage
settings. Operators (`A @ B`, `A + B`) and constructors print nothing.

```python
import pycauset as pc
pc.debug_mode = True

A = pc.ones((2000, 2000))
x = pc.solve(A + pc.identity(2000), pc.ones(2000))
# [pycauset] solve DenseMatrix 2000x2000 float64 RAM with RHS DenseVector 2000 float64 RAM
# [pycauset] solve: 0.05s
```

A product is computed when its values are first needed, so the time printed for `pc.matmul`
is the time to set it up; `pc.materialize(pc.matmul(A, A))` computes it.

## Status

Pre-alpha, no backwards compatibility between versions. Release 1 is the linear-algebra engine with the causal-set basics, CPU only; GPU support and the rest of the physics layer come in later releases ([Roadmap](https://brorh.github.io/pycauset/project/Roadmap/)).

## Documentation

Guides, API reference, and the roadmap: [brorh.github.io/pycauset](https://brorh.github.io/pycauset/)

## License

[MIT](https://opensource.org/licenses/MIT). If you use PyCauset in your research, please cite [the repository](https://github.com/BrorH/pycauset).

Questions and ideas: bror dot hjemgaard at gmail dot com

This repository contains AI-generated code.
