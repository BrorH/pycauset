# Installation

```bash
pip install pycauset
```

## Requirements

- Python 3.10 or later
- 64-bit Linux or Windows: wheels are published for both. There are no macOS wheels, and a
  build on macOS is untested; the [changelog](https://github.com/BrorH/pycauset/blob/main/CHANGELOG.md) records when a platform is added.

## Dependencies

Installed with PyCauset:

| package | version | used for |
|---|---|---|
| NumPy | 2.0 or later | arrays in and out, the reference for dtypes and results |
| Plotly | 5.0 or later | the plots ([`pycauset.vis`](../docs/pycauset.vis/index.md)) |

Bundled inside the wheel, nothing to install: OpenBLAS with LAPACK, from the
`scipy-openblas64` build that NumPy and SciPy use.

## Building from source

You need a C++20 compiler and CMake 3.24 or later:

- **Windows**: Visual Studio 2022 or its Build Tools, with the "Desktop development with C++"
  workload.
- **Linux**: `g++` or `clang` (on Debian and Ubuntu, `sudo apt install build-essential cmake`).

Then, in a clone of the repository:

```bash
git clone https://github.com/BrorH/pycauset.git
cd pycauset
pip install .          # or `pip install -e .` for an editable install
```

pip fetches the build tools and the OpenBLAS build itself; no system BLAS is needed.

## Rebuilding during development

If you change the C++ engine, you do not need to reinstall after each change:
[[internals/Build System|Build System]] shows how to rebuild only the extension and run from the
source tree.
