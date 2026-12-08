# Linux Test Notes

## 2026-12-08: `eigvalsh` on a causal matrix, n=10,000

### Observation

A causal matrix of size `n=10000` was created, then the following calculation was run:

```python
iD = 0.5j * (C - C.T)
w = pc.eigvalsh(iD)
```

The calculation took much longer than expected. `Ctrl+C` did not stop it; the process had to be killed through the system monitor. No elapsed time, peak memory, CPU utilization, traceback, or completed result was recorded. This is a user-reported observation, not yet a controlled benchmark or a diagnosis of the cause.

### Machine and runtime

- OS: Ubuntu 24.04.5 LTS, Linux kernel `6.8.0-142-generic`, x86_64
- CPU: 11th Gen Intel Core i7-1165G7 @ 2.80 GHz; 4 cores / 8 logical CPUs; reported max frequency 4.7 GHz
- RAM: 15 GiB total; at the time specs were collected, 7.6 GiB available
- Swap: 2.0 GiB total; 264 MiB in use at the time specs were collected
- Storage: `/home/bror/Documents/pycauset` is on `/dev/nvme0n1p5`; 422 GiB total, 224 GiB available at the time specs were collected
- Python: 3.12.3 in the repository `.venv`
- PyCauset: 0.6.2.dev79
- NumPy: 2.5.5

The memory, swap, and disk figures above are snapshots collected after the report, not measurements during the eigensolver run.

## 2026-12-08: printing a vector shows no values

### Observation

`w = pc.eigvalsh(iD)` on a 100 x 100 causal matrix, then `print(w)`, printed only
`<DenseVector shape=(100,) dtype=float64 transposed=False>`. NumPy prints the values; the expectation was a readable listing of them.

### Reproduced (PyCauset 0.6.2.dev79, NumPy 2.5.5, Python 3.12.3)

```python
v = pc.eigvalsh(pc.matrix(np.diag([1., 2., 3.])))
print(v)             # <DenseVector shape=(3,) dtype=float64 transposed=False>
np.asarray(v)        # [1. 2. 3.]
pc.to_numpy(v)       # [1. 2. 3.]
list(v)              # [1.0, 2.0, 3.0]
```

`__str__` simply calls `__repr__` (`__repr__` / `__str__` of the vector class in src/bindings/bind_vector.cpp). The matrix `repr` is a shape-only summary as well. The summary form is asserted by tests: tests/engine/test_interop.py (`test_vector_indexing_and_repr`, `test_transposed_vector_repr_and_str`), tests/engine/test_api_surface.py (matrix repr), and tests/blockmatrix (repr must not trigger a lazy computation or a read).

### Status

Not changed; recorded only. Whether `print` / `str` should show values (for example the first and last few, as NumPy does past 1000 elements) while `repr` stays a cheap summary is a product decision. Workaround: `print(np.asarray(w))`.

## 2026-12-08: dtype warning on `0.5j * (C - C.T)`

### Observation

Building the Pauli-Jordan matrix from a causal matrix, `iD = 0.5j * (C - C.T)`, printed:

```
sys:1: PyCausetDTypeWarning: pycauset subtract: bit operands are counted in an integer dtype (NumPy keeps bool, where True + True is True).
```

### Maintainer's position

The warning is not useful to anyone, and overly verbose warnings like it must go. This is a request to remove it; nothing was changed or verified in code.

### Pointers (from reading, not tested)

The message text is built in `maybe_warn_bit_promotes_to_int32` in src/bindings/numpy_import.hpp, called from the matrix, vector and `matrix_power` bindings. tests/engine/test_warnings.py and tests/engine/test_regressions.py assert it, and README.md, Quickstart.md, Differences from NumPy.md and Warnings & Exceptions.md describe it. VERIFY row 10 already asks whether the library should warn on its own headline operations.

## 2026-12-08: no Pauli-Jordan function

### Observation

The docs offer no function that builds the Pauli-Jordan matrix from a causal matrix; the user had to write `iD = 0.5j * (C - C.T)` by hand. There should be such a function.

### Maintainer's position

A named function taking a causal matrix and returning the Pauli-Jordan matrix is wanted. Its name and return value are still to be decided (review/NEXT.md section 5 already lists "the named Pauli-Jordan function" as an open question for the maintainer). Recorded only; nothing was checked or implemented.

## 2026-12-08: documentation search does not jump to a function's page

### Observation

In the API documentation and guides, searching for a function name (the example was `eig_skew`) and pressing Enter should open that function's page directly. Today the user has to scroll a list of pages that merely mention the name.

### Maintainer's position

An exact function name should go straight to its API page. Recorded only; the docs site search was not inspected or tested, and no cause is known.

## 2026-12-08: top-k eigen calls are real-only, and the eig API is too complicated

### Observation

`pc.eigvals_skew(iD, 5)` on `iD = 0.5j * (C - C.T)` (complex, Hermitian) raised `TypeError: eigvals_skew: real matrices only (bool, integer, float); got complex_float64`. Reproduced: `eig_skew` and `eigvals_arnoldi` refuse a complex matrix the same way, and wrapping it in `pc.hermitian(...)` changes nothing (the check is on the dtype, not the structure). `pc.eigvalsh(iD)` works, but computes all n eigenvalues.

Workaround that was checked on n=100: take the top-k of the real skew-symmetric `A = 0.5 * (C - C.T)` with `pc.eig_skew(A, k)`, then multiply the eigenvalues by 1j. They match NumPy's `eigvalsh` and the eigenvector residuals are about 3e-14.

### Maintainer's position

- Top-k must work for basically any matrix, not only real skew-symmetric ones.
- The current eigen API is too complicated for an average user: they should not need to know about Arnoldi versus the skew solver. `pc.eig(M, k=10)` should give the top 10 eigenvalues and eigenvectors of an arbitrary `M`, and the same for `pc.eigvals` and `pc.eigvecs`. PyCauset picks the right computation from the matrix type and content.
- Likewise `pc.eig` versus `pc.eigh`: calling `pc.eigh` stays fine, but when a Hermitian matrix is passed to `pc.eig`, it should recognise that (metadata and similar, where it can be known) and use the best eigen-solver. Where PyCauset cannot know, the user who knows the matrix is Hermitian calls `pc.eigh`; the library does not have to hold their hand there.

Recorded only; no design or code yet. Note the project rule that guesses may inform but never decide (CLAUDE.md, review/README.md rule 12), so any recognition of Hermitian input must be exact or by structure, not a sampled guess.

## 2026-12-08: printing vectors and matrices from `eigh` shows no values

### Observation

`pc.eigh(iD)` returns `(w, V)` and printing it shows only object summaries (a `DenseVector`, a matrix), not a listing of values like NumPy. This is the same behaviour as the earlier `print(w)` note above, now seen for `eigh` results too.

### Maintainer's position

The printing of these objects (vectors, matrices, results of `eig` calls) needs an overhaul so they print readable values like NumPy. Recorded only; the `eigh` output was not run in this note.
