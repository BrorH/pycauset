# Contributing to PyCauset

Thank you for your interest in contributing to PyCauset! Bug reports, bug fixes and documentation corrections are welcome. Until Release 1 is out the project is in a **feature freeze**: nothing new is added ([[project/Roadmap|Roadmap]]; the work queue is `review/R1.md` in the repository), so please open an issue before writing a feature.

Before you start, read the project protocols:

- [[project/protocols/index|project/protocols/]]
- [[project/protocols/Documentation Protocol|Documentation Protocol]]

## Getting Started

### Prerequisites

To build PyCauset from source, you will need:

*   **Python 3.10+** and **NumPy 2** (CI tests Python 3.12)
*   **C++ Compiler**:
    *   **Windows**: Visual Studio 2022 (Desktop development with C++)
    *   **Linux**: GCC or Clang
    *   **macOS**: not supported in Release 1 (it built with the Xcode Command Line Tools and had failing tests when its CI job was removed)
*   **CMake 3.24+**
*   `pip install scipy-openblas64==0.3.34.481.3` (the engine's BLAS / LAPACK, pinned in `pyproject.toml`; no system OpenBLAS)

### Setting Up the Development Environment

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/BrorH/pycauset.git
    cd pycauset
    ```

2.  **Create a Virtual Environment**:
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\Activate.ps1
    # Linux/macOS
    source .venv/bin/activate
    ```

3.  **Install from source** (this builds the native extension via `scikit-build-core`):
    ```bash
    pip install -e .
    ```

## Building the Project

`pip install -e .` is the build on every platform. On Windows, `./tools/build.ps1` wraps
it (choose the Python with `-PythonVersion`). For quick rebuilds of the extension alone,
see [[internals/Build System|Build System]].

## Running Tests

PyCauset has a test suite covering both the C++ core and the Python interface.

### Python Tests
The tests import `pycauset` from `python/` (`pythonpath` in `pyproject.toml`), so the compiled
module must sit next to the sources: build it ([[internals/Build System|Build System]]) and copy
`_pycauset*.so` (Linux) or `_pycauset.pyd` (Windows) into `python/pycauset/`. To test what
`pip install .` installed instead, add `-o pythonpath=` to each command, as CI does.
```bash
pytest                          # tests/engine and tests/blockmatrix
PYCAUSET_LAZY=0 pytest tests/engine
pytest tests/atlas              # every op x dtype x structure x view against NumPy
```

### C++ Unit Tests
Configure with `-DBUILD_TESTS=ON`, then `ctest --test-dir <build dir>`.

See [[internals/Testing & Benchmarks|Testing & Benchmarks]].

## Coding Standards

Read [[project/protocols/Adding Operations|Adding Operations]] before adding or changing an
operation, and [[project/protocols/Adding Types|Adding Types]] for a structure or dtype.

### C++
*   **C++20**, RAII; headers in `include/`, implementation in `src/`, bindings (`pybind11`)
    in `src/bindings/`.
*   The engine core builds warning-free: `-DPYCAUSET_WERROR=ON` (`-Wall -Wextra -Werror`)
    is on in the Linux CI job.
*   No output from the engine (no `std::cout` / `std::cerr`) and no silent fallbacks: an
    error raises.

### Python
*   Follow **PEP 8**; use type hints.
*   `ruff check python tests benchmarks tools` must be clean (CI gate; rules in pyproject.toml, including the import order: pycauset before NumPy).
*   Every public function and class has a page under `documentation/docs/` (a test checks).

## Documentation

Documentation is written in Markdown and built with MkDocs.

Install documentation dependencies:

```bash
pip install -r requirements-docs.txt
```

If you are changing behavior, remember the docs checklist in [[project/protocols/Documentation Protocol|Documentation Protocol]].

```bash
# Serve documentation locally
mkdocs serve
```

## Submitting a change

The maintainer commits and pushes straight to `main`. CI runs on every push and pull request:
ruff and the dead-code check, the documentation build, the suites on Linux and Windows and the
C++ tests; the sanitizers run for every change that is not prose only. Without push access,
send a pull request from a fork:

1.  Fork the repository and create a branch.
2.  Make the change with its regression test (`tests/engine/test_regressions.py` for a fix)
    and its documentation in the same commit.
3.  Run the gates: the three test commands above, `ruff check python tests benchmarks tools`,
    `python tools/check_dead_code.py` (needs `skylos==5.8.0`),
    `PYTHONPATH=python python tools/gen_stub.py --check` and `mkdocs build --strict`.
4.  Push the branch and open a pull request against `main`.
