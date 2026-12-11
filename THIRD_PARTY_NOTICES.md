# Third-Party Notices

PyCauset builds on and bundles the following open-source components. Each is
distributed under its own license; this file records the attribution required
by those licenses. For PyCauset's own license, see `LICENSE` (MIT).

## Bundled in the wheels

### OpenBLAS with LAPACK, from `scipy-openblas64` (0.3.34.481.3)
- **What:** the engine's BLAS and LAPACK: the prebuilt 64-bit-integer OpenBLAS that NumPy and
  SciPy are built from, the `scipy-openblas64` Python package (pinned in `pyproject.toml`).
  Linked at build time; the wheel repair step (auditwheel on Linux, delvewheel on Windows)
  copies its shared library (`libscipy_openblas64_`) into each wheel.
- **Licenses**, as listed in the package's own `LICENSE.txt` (in its `.dist-info/licenses/`):
  - the package: BSD-2-Clause, © 2021 MacPython;
  - OpenBLAS: BSD-3-Clause, © 2011-2014 The OpenBLAS Project, <https://github.com/OpenMathLib/OpenBLAS/>;
  - LAPACK (bundled in OpenBLAS): BSD-3-Clause, © 1992-2013 The University of Tennessee and
    The University of Tennessee Research Foundation, © 2000-2013 The University of California
    Berkeley, © 2006-2013 The University of Colorado Denver;
  - the GCC runtime library (libgfortran and its companions, statically linked into the
    OpenBLAS library): GPL-3.0 with the GCC Runtime Library Exception 3.1,
    <https://gcc.gnu.org/>.

### Eigen (3.4.0)
- **License:** Mozilla Public License 2.0 (primary). Some files contain
  third-party code under BSD-2/3-Clause, LGPL 2.1, or MINPACK licenses.
- **Attribution:** © Eigen authors, <https://eigen.tuxfamily.org>
- **Use:** header-only, compiled into the engine (`_pycauset`) for the iterative
  eigensolvers. Source: an installed Eigen 3.4, or fetched via CMake FetchContent
  (`eigen-3.4.0.zip`).

### Spectra (1.0.1)
- **License:** Mozilla Public License 2.0.
- **Attribution:** © Yixuan Qiu and contributors, <https://spectralib.org>
- **Use:** header-only, compiled into the engine (`_pycauset`) for `eigvals_arnoldi`
  and the top-k eigensolvers of non-symmetric matrices (restarted Arnoldi).

### pybind11 (2.12.0)
- **License:** BSD-3-Clause.
- **Attribution:** © 2016 Wenzel Jakob <wenzel.jakob@epfl.ch> and contributors.
- **Use:** header-only, compiled into the extension. Source: an installed pybind11 2.x, or
  fetched via CMake FetchContent (v2.12.0).

## Test-only (not in the wheels)

### GoogleTest (1.14.0)
- **License:** BSD-3-Clause.
- **Attribution:** © Google Inc. and contributors.
- Used only by the C++ test targets (`-DBUILD_TESTS=ON`).

## Runtime dependencies (installed by pip, not bundled)

- **NumPy** (>= 2.0): BSD-3-Clause.
- **plotly** (>= 5.0.0): MIT.

## Build-time dependencies (not bundled)

- **scikit-build-core**: Apache-2.0.
- **setuptools_scm**: MIT.

## Optional, not built by default

- **CUDA Toolkit** (`ENABLE_CUDA`, the experimental code in `experimental/cuda`): NVIDIA CUDA
  is proprietary and is **not bundled**; the published wheels are built without it. See
  NVIDIA's EULA at <https://docs.nvidia.com/cuda/eula/>.
