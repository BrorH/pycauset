<div align="center">
  <img src="https://raw.githubusercontent.com/BrorH/pycauset/main/documentation/docs/assets/logo/logo.png" width="150" alt="PyCauset Logo" style="vertical-align: middle; margin-right: 20px;">
  <img src="https://raw.githubusercontent.com/BrorH/pycauset/main/documentation/docs/assets/logo/logo-text-colour.png" width="300" alt="PyCauset Text" style="vertical-align: middle;">

  <br><br>

[![Documentation](https://img.shields.io/badge/docs-live-blue)](https://brorh.github.io/pycauset/)
[![PyPI version](https://badge.fury.io/py/pycauset.svg)](https://badge.fury.io/py/pycauset)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

## A causal set library with NumPy's interface

PyCauset is a Python library for causal sets and the matrices that describe them. A
[causal set](https://en.wikipedia.org/wiki/Causal_sets) is a set of events ordered by "x can
influence y"; causal set theory uses them as a discrete model of spacetime, made by scattering
("sprinkling") events at random through a region of spacetime. Most of what one computes about
a causal set, from how many events lie between two others to its quantum field propagators, is
linear algebra on its causal matrix. PyCauset gives you the causal sets and that linear
algebra in one place.

```pycon
>>> import pycauset as pc
>>> c = pc.causet(500, seed=1)       # 500 events sprinkled into 2D flat spacetime
>>> C = c.C                          # the causal matrix: C[i, j] = 1 when i precedes j
>>> C.sum()                          # related pairs
64054
>>> len(c.interval(10, 450))         # events between event 10 and event 450
251
>>> C.dot(C)[10, 450]                # the same count, from a matrix product
251
```

The matrices underneath are general: [`pc.matrix`](https://brorh.github.io/pycauset/docs/functions/pycauset.matrix/), [`pc.solve`](https://brorh.github.io/pycauset/docs/functions/pycauset.solve/), [`pc.eigh`](https://brorh.github.io/pycauset/docs/functions/pycauset.eigh/) and the rest work as
in NumPy. What differs is storage: each matrix keeps only what its structure needs. A causal
matrix of a million events is 62.5 GB as bits in one triangle, where NumPy would need 8 TB of
floats, and a matrix too large for memory is kept in a file, so the same code runs on a set of
ten events or of a million.

## Installation

```bash
pip install pycauset
```

Requires Python 3.10 or later on 64-bit Linux or Windows (there are no macOS wheels).

Dependencies, installed with it:

- NumPy 2 or later
- Plotly 5 or later (the plots)

From source: `git clone https://github.com/BrorH/pycauset.git`, then `pip install .` in the
clone (a C++20 compiler and CMake; see the
[Installation guide](https://brorh.github.io/pycauset/guides/Installation/)).

## Documentation

[brorh.github.io/pycauset](https://brorh.github.io/pycauset/), starting with the
[Quickstart](https://brorh.github.io/pycauset/guides/Quickstart/). Measurements against NumPy
and SciPy are in [BENCHMARKS.md](BENCHMARKS.md).

## Status

Pre-alpha: versions are not backwards compatible. Planned work is in the
[Roadmap](https://brorh.github.io/pycauset/project/Roadmap/); what changed in each version is
in [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](https://opensource.org/licenses/MIT). If you use PyCauset in your research, please cite
[the repository](https://github.com/BrorH/pycauset).

Questions and ideas: bror dot hjemgaard at gmail dot com

This repository contains AI-generated code.
