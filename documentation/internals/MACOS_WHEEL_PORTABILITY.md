# macOS wheel portability

macOS is not supported in Release 1 (no Mac to test on; maintainer, 2026-12-05): its CI job,
which had failing tests, is removed, and the wheel builds (the check and the release) cover
Linux and Windows only. `.github/workflows/wheels.yml` keeps its macOS settings, used only if
a run names a macOS runner. This page records what a macOS wheel needs, for when macOS comes
back.

## State of the build

- **BLAS / LAPACK** come from the `scipy-openblas64` wheel on every platform; there is no
  system OpenBLAS and no OpenBLAS source build in `CMakeLists.txt`.
- **No OpenMP runtime:** the engine has its own thread pool (`-fopenmp-simd` only vectorises
  loops and needs no `libomp`).
- **The workflow is behind the build:** the macOS settings of `wheels.yml` still pin
  `MACOSX_DEPLOYMENT_TARGET="15.0"`, install Homebrew's `openblas` and `libomp` and pass
  OpenMP compile and link flags. Homebrew bottles are built against the runner's macOS, so a
  wheel linked to them needs macOS 15; the pin states that honestly. None of those libraries
  is used by the build any more.

## What is left to do (after Release 1)

1. Remove the Homebrew `openblas` / `libomp` install and the OpenMP flags from the macOS
   settings of `wheels.yml`.
2. Lower `MACOSX_DEPLOYMENT_TARGET` to what the compiler and the `scipy-openblas64` wheel
   allow, and let `delocate` confirm the wheel bundles nothing built for a newer macOS.
3. Smoke-test the wheel on the oldest macOS runner available (`tools/test_wheel.py`), then on
   a real machine.
4. First put a macOS job back in `ci.yml` (the Linux job's steps; it was removed
   2026-12-05) and fix its test failures: a wheel that installs is not a supported platform.

## Uploads

PyPI uploads are not part of a push: `publish.yml` builds through `wheels.yml` and uploads
only for a published GitHub Release that is not a pre-release (a manual run builds and
checks, and uploads nothing). See [[project/protocols/Release Process|Release Process]].
