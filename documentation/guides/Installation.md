# Installation

```bash
pip install pycauset
```

## Requirements

- Python 3.10 or later
- 64-bit (x86-64) Linux with glibc 2.27 or later, or 64-bit Windows: wheels are published for
  CPython 3.10 to 3.13. On other Pythons (3.14) or machines (ARM Linux), `pip install pycauset`
  builds from source (below).
- **macOS is not supported yet**: there are no macOS wheels, and a build on macOS is neither
  tested nor expected to work. Support may come later, with no date set; the
  [changelog](https://github.com/BrorH/pycauset/blob/main/CHANGELOG.md) records when a platform is added.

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

pip fetches the build tools and the OpenBLAS build itself; no system BLAS is needed. The build
also downloads the Eigen and Spectra headers (from gitlab.com and github.com archives) unless
they are installed: behind a proxy that refuses those downloads, install them first (on Debian and
Ubuntu, `sudo apt install libeigen3-dev libspectra-dev`), or see
[[internals/Build System|Build System]] for local copies.

The engine is template-heavy: a build takes about 11 minutes with 4 parallel compiles on a fast
machine and about an hour with 2, and each parallel compile can need up to 2.5 GB of memory. On a machine with less than 4 GB per core,
limit the parallel compiles: `CMAKE_BUILD_PARALLEL_LEVEL=2 pip install .`.

## Rebuilding during development

If you change the C++ engine, you do not need to reinstall after each change:
[[internals/Build System|Build System]] shows how to rebuild only the extension and run from the
source tree.
