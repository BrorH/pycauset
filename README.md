<div align="center">
  <img src="https://raw.githubusercontent.com/BrorH/pycauset/main/documentation/docs/assets/logo/logo.png" width="150" alt="PyCauset Logo" style="vertical-align: middle; margin-right: 20px;">
  <img src="https://raw.githubusercontent.com/BrorH/pycauset/main/documentation/docs/assets/logo/logo-text-colour.png" width="300" alt="PyCauset Text" style="vertical-align: middle;">

  <br><br>

[![Documentation](https://img.shields.io/badge/docs-live-blue)](https://brorh.github.io/pycauset/)
[![PyPI version](https://badge.fury.io/py/pycauset.svg)](https://badge.fury.io/py/pycauset)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

## A causal set library with NumPy's interface

PyCauset is a Python library for causal sets and the very large matrices that describe them,
with NumPy's interface. A [causal set](https://en.wikipedia.org/wiki/Causal_sets) is a set of
events in which some pairs are ordered, one before the other. Causal set theory uses them as a
discrete model of spacetime, made by scattering ("sprinkling") events at random through a region
of spacetime. Most questions about a causal set, from how many events lie between two others to
how a quantum field behaves on it, are linear algebra on its causal matrix, which has a row and
a column for every event. PyCauset handles both, at any size: a matrix too large for memory is
kept in a file, and the same code runs on ten events or a million.

```pycon
>>> import pycauset as pc
>>> st = pc.spacetime.MinkowskiDiamond(2)    # a region of 2D flat spacetime
>>> c = st.sprinkle(500, seed=1)      # 500 events sprinkled into it
>>> C = c.C                          # the causal matrix: C[i, j] = 1 when i precedes j
>>> C.sum()                          # related pairs
62047
>>> len(c.interval(10, 450))         # events between event 10 and event 450
220
>>> C.dot(C)[10, 450]                # the same count, from a matrix product
220
```

The matrices underneath are general: [`pc.matrix`](https://brorh.github.io/pycauset/docs/functions/pycauset.matrix/), [`pc.solve`](https://brorh.github.io/pycauset/docs/functions/pycauset.solve/), [`pc.eigh`](https://brorh.github.io/pycauset/docs/functions/pycauset.eigh/) and the rest work as
in NumPy. What differs is scale:

- **Only what the structure needs.** A causal matrix of a million events is 62.5 GB as bits in
  one triangle, where NumPy would need 8 TB of floats; a symmetric matrix keeps one triangle, a
  diagonal matrix its diagonal.
- **Larger than memory.** On a desktop with 32 GB of RAM, a causal set of a million events
  (its causal matrix a 62.5 GB file) was built in about 3 minutes, and the 10 largest
  eigenvalues of a million by million matrix made from it found in about 6
  ([benchmarks](BENCHMARKS.md)).
- **Only what you ask for.** `A.dot(B)` is computed when first used, and its trace reads only
  the diagonal; the largest eigenvalues need no dense copy of the matrix.

## Installation

```bash
pip install pycauset
```

Requires Python 3.10 or later. Wheels are published for CPython 3.10 to 3.13 on 64-bit (x86-64)
Linux with glibc 2.27 or later and on 64-bit Windows; on other Pythons (3.14) or machines (ARM
Linux), `pip install pycauset` builds from source. macOS is not supported yet: there are
no macOS wheels and no macOS testing. Support may come later, with no date set.

Dependencies, installed with it:

- NumPy 2 or later
- Plotly 5 or later (the plots)

From source: `git clone https://github.com/BrorH/pycauset.git`, then `pip install .` in the
clone (a C++20 compiler and CMake; see the
[Installation guide](https://brorh.github.io/pycauset/guides/Installation/)).

## Documentation

The documentation is at [brorh.github.io/pycauset](https://brorh.github.io/pycauset/); start
with the [Quickstart](https://brorh.github.io/pycauset/guides/Quickstart/). Measurements against NumPy
and SciPy are in [BENCHMARKS.md](BENCHMARKS.md). Contributors start with the engine map,
[documentation/internals/Architecture.md](documentation/internals/Architecture.md): every component, how they fit together, and where to read more.

## Status

Pre-alpha: versions are not backwards compatible. Planned work is in the
[Roadmap](https://brorh.github.io/pycauset/project/Roadmap/); what changed in each version is
in [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](https://opensource.org/licenses/MIT). If you use PyCauset in your research, please cite
[the repository](https://github.com/BrorH/pycauset).

Questions and ideas: bror dot hjemgaard at gmail dot com

This repository contains AI-generated code.
