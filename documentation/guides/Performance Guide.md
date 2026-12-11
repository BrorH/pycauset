# Performance Guide

PyCauset runs on the CPU: its own thread pool for element-wise kernels, reductions and
structured products, OpenBLAS/LAPACK for dense products, solves and decompositions (one thread
setting caps both, `pc.set_num_threads`). This page covers what is fast, what to avoid, and the few
settings that matter. (A CUDA backend exists in `experimental/cuda` but is not built or
supported.)

## Threads

By default PyCauset's own kernels use every CPU the process may run on, and its OpenBLAS the
physical cores among them (a core's second hardware thread slows OpenBLAS's factorizations
down; see `pc.set_num_threads`). `pc.set_num_threads(n)` sets PyCauset's count to `n` and
OpenBLAS's to `n` or the physical cores, whichever is fewer (more oversubscribes the CPUs:
factorizations ran 10-30x slower).

NumPy brings its own OpenBLAS. By default each thread pool (PyCauset's own threads, PyCauset's
OpenBLAS, NumPy's OpenBLAS) can keep its threads spinning after a call (OpenBLAS for about
0.1 s), which starves whichever pool runs next: alternating NumPy and PyCauset calls made either
one up to ~3× slower.

`import pycauset` therefore sets one default before any BLAS library loads (a value you set
yourself is kept):

| variable | default set by PyCauset | effect |
|---|---|---|
| `OPENBLAS_THREAD_TIMEOUT` | `18` | OpenBLAS threads spin about 0.1 ms after a call (default: about 0.1 s): enough to stay awake inside one factorization, too short to starve the other pool |

NumPy's OpenBLAS reads the variable when NumPy is first imported, so **import pycauset
before numpy** (or export `OPENBLAS_THREAD_TIMEOUT=18` in your shell) to cover NumPy's
threads as well. This matters: with NumPy imported first, NumPy's OpenBLAS threads spin after
every NumPy call and PyCauset's BLAS/LAPACK operations run next to them up to 50x slower
(measured: Frobenius norm of a 1024 x 1024 matrix 32 ms instead of 0.7 ms; 384 x 384 matmul
4-12 ms instead of 1.1 ms). PyCauset does not warn at import (a warning there broke test
suites run with warnings as errors, and NumPy is usually imported first, often by another
package); `pycauset._numpy_imported_first` tells whether this process is affected.

## How fast, compared with NumPy

Measured on a 4-vCPU Linux machine (the repository's
[`benchmarks/parity.py`](https://github.com/BrorH/pycauset/blob/main/benchmarks/parity.py), float64, N = 1024, 2026-12-04;
ratios vary by about ±10% between runs):

| operation | PyCauset vs NumPy |
|---|---|
| `A @ B`, `svd`, `pinv`, `matrix_rank`, `eig`, `lstsq` | at parity (1.0–1.1×) |
| `eigh`, `eigvalsh`, `qr` | 1.1–1.2× faster |
| `dot` of two 10^6-element vectors | 0.4–0.5× (sums in fixed blocks, so the result does not depend on the thread count) |
| `A + B`, `A * B` | 2.7–4.2× faster (multithreaded) |
| `solve`, `inv`, `det`, `slogdet` | 1.5–1.9× faster |
| `cholesky` | 3.6–3.9× faster |
| import from and export to NumPy | 2–3.4× faster |

**CPUs with AVX-512** (recent Intel server chips, AMD from Zen 4): NumPy and its OpenBLAS use
512-bit instructions there and PyCauset's kernels stop at AVX2 (one exception: the popcount of
dense bit-matrix products uses AVX-512 where the CPU has it), so a few operations on
matrices around 1,000 x 1,000 run at a fifth to a half of NumPy's speed on such a machine:
matrix-vector products of the packed classes (symmetric, triangular), comparisons, `~`,
`outer`, `max` / `min` of int8 and bool data, and norms of a scaled matrix. Every operation's
typical case is still at NumPy's speed or better, and the packed matrix-vector products are
ahead again from n = 2,000 (real) to 4,000 (complex64). AVX-512 kernels are planned after Release 1.

Where PyCauset is structurally ahead:

* **Causal (bit) matrices.** A causal matrix stores 1 bit per relation: 8× less than a
  NumPy `bool` array, 64× less than float64. Products read the packed bits: `C @ C` adds
  bit rows (a 3D diamond, n = 2000: 6 ms; NumPy's fastest route, float32 BLAS, 25 ms),
  `C @ v` and `v @ C` visit the set bits (at or ahead of NumPy's float32 `gemv` from
  n = 2000), and powers such as `matrix_power(C, 3)` sum in int32 while the counts provably
  fit (n = 2000: 23 ms, NumPy 46 ms). Dense bit products use word-level popcount.
  `pc.sum(C)` counts the relations from the bits (n = 20,000 in 2 ms).
* **Structured results.** `C + C.T` and `C - C.T` are read from `C`'s bits without being
  written out, and iterative eigensolvers work on them directly: the top of the spectrum of
  `C - C.T` for n = 20,000 in about 2 s and 100 MB. See the
  [[guides/Lazy Evaluation|Lazy Evaluation guide]].
* **Exact integers.** Integer matrix products run exactly through float64 BLAS when the
  values provably fit (50× faster than an integer kernel); sums and dot products of integer
  arrays are exact Python ints.
* **Larger than RAM.** Matrices above the memory threshold are file-backed (memory-mapped)
  and operations work on them out of core.

## Memory: RAM first, then disk

Matrices live in RAM until their size passes the memory threshold; larger ones are backed by
files in the backing directory and memory-mapped.

```python
import pycauset as pc

pc.set_backing_dir("./storage")                # where file-backed matrices go
pc.set_memory_threshold(256 * 1024**2)         # bytes; larger matrices use files
```

Out of core, operations run on the mapped files and the OS pages
([[internals/Out of Core.md|Out of Core]]); after `pc.set_io_trace(True)`, `pc.last_io_trace(op)` shows each operand's storage.

## Things to avoid

* **Element-by-element loops in Python** (`for i ...: A[i, j]`): each access is a Python
  call. Use whole-matrix operations, slicing, or `np.asarray(A)` once.
* **Converting back and forth with NumPy inside a loop**: each `np.asarray(A)` copies the
  matrix.

## See also

- [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]]
- [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]]
- [[guides/Lazy Evaluation|Lazy Evaluation]]
- [[internals/Out of Core.md|Out of Core]]
