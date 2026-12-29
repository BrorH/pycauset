## Past the memory on the Windows PC, 29 December 2026

Runs: `benchmarks/db`, suite `past_memory_pc`. Findings 880 to 882 and 885 to 895.

r2 at 123ac880, MSVC build, Windows 11, i9-10850K, 32 GB (26 to 28 GB free at the start of a call), NumPy 2.4.0 as the oracle. One run each, one process each, operand files not in memory at the start. A guard outside the process stopped a call after 15 minutes, or when free memory fell under 2 GB, or free disk under 30 GB. Measured / planned in GB. "Peak" is private memory added by the call (the kernel's own peak counter); bytes are the drive's, whole machine. "Values" compares chosen rows and sums with NumPy (products and factorizations through a random vector, to 1e-8 or better).

Operands: A dense float64 71,000 (40.3 GB). T, S triangular and symmetric float64 96,000 (36.9 GB). C causal bits 800,000 (40 GB). a and s two dense matrices of 54,000 (23.3 GB each). b dense 48,000 (18.4 GB). V vector 3 billion float64 (24 GB). K causal bits 150,000 (1.4 GB).

### Once through

| Call | Ended | Time | Peak | Read | Written | Lowest free | Values |
|---|---|---|---|---|---|---|---|
| A + 1 | finished | 48.8 s | 0.55 / 0 | 40.3 / 40.3 | 40.4 / 40.3 | 8.1 | equal |
| A > 0.5 | finished | 18.9 s | 0.78 / 0.63 | 40.3 / 40.3 | 0 / 0 | 7.8 | equal |
| abs(A) | finished | 51.0 s | 0.55 / 0 | 40.3 / 40.3 | 40.4 / 40.3 | 8.1 | equal |
| cumsum(A, axis=1) | finished | 52.0 s | 0.56 / 0 | 40.4 / 40.3 | 40.4 / 40.3 | 7.9 | equal |
| A.sum() | finished | 18.3 s | 0.14 / 0 | 40.3 / 40.3 | 0 / 0 | 8.5 | equal |
| A.sum(axis=0) | finished | 16.0 s | 0.21 / 0 | 40.4 / 40.3 | 0 / 0 | 8.4 | equal |
| a * s | finished | 19.9 s | 23.5 / 23.3 | 46.7 / 46.7 | 0.1 / 0 | 4.7 | equal |
| divmod(a, x) | finished | 39.6 s | 23.6 / 23.3 | **46.7 / 23.3** | **23.3 / 0** | 4.8 | equal; two calls, the preview shows the first |
| T.sum() | finished | **105.2 s** | 0.88 / 0 | 36.9 / 36.9 | 0 / 0 | 7.5 | equal |
| T.sum(axis=0) | finished | 19.1 s | 0.10 / 0 | 36.9 / 36.9 | 0 / 0 | 25.5 | equal |
| T + 1 (becomes dense) | finished | 80.0 s | 0.74 / 0 | 37.1 / 36.9 | 73.8 / 73.7 | 7.4 | equal |
| T * T | finished | 54.2 s | 0.62 / 0 | **36.9 / 73.7** | 36.9 / 36.9 | 7.7 | equal |
| T > 0.5 | finished | 17.0 s | 0.76 / 0.58 | 36.9 / 36.9 | 0 / 0 | 7.3 | equal |
| abs(T) | finished | 46.7 s | 0.61 / 0 | 36.9 / 36.9 | 36.9 / 36.9 | 7.6 | equal |
| cumsum(T, axis=1) | finished | 51.4 s | 0.60 / 0 | 36.9 / 36.9 | 36.9 / 36.9 | 7.5 | equal |
| S.sum() | finished | **107.1 s** | 0.88 / 0 | 36.9 / 36.9 | 0 / 0 | 7.9 | equal |
| S.sum(axis=0) | finished | 18.6 s | 0.39 / 0 | 36.9 / 36.9 | 0 / 0 | 25.6 | equal |
| S + 1 | finished | 47.6 s | 0.60 / 0 | 37.0 / 36.9 | 36.9 / 36.9 | 7.5 | equal |
| S * S | finished | 47.4 s | 0.62 / 0 | **36.9 / 73.7** | 36.9 / 36.9 | 7.4 | equal |
| S > 0.5 | finished | 16.9 s | 1.37 / 1.16 | 36.9 / 36.9 | 0 / 0 | 6.7 | equal |
| abs(S) | finished | 45.4 s | 0.60 / 0 | 37.1 / 36.9 | 36.9 / 36.9 | 7.5 | equal |
| cumsum(S, axis=1) (becomes dense) | finished | **701.6 s** | **1.48 / 0** | **95.7 / 36.9** | 74.2 / 73.7 | 17.5 | equal |
| C.sum() | finished | 16.0 s | 0.18 / 0 | 40.1 / 40.0 | 0.1 / 0 | 7.6 | not checked |
| C.sum(axis=0) | finished | 14.5 s | 0.54 / 0 | 40.0 / 40.0 | 0 / 0 | 7.5 | not checked |
| C > 0.5 | finished | 59.6 s | 0.45 / 0 | 40.0 / 40.0 | 40.0 / 40.0 | 7.3 | equal |
| C * C | finished | 61.0 s | 0.46 / 0 | **40.0 / 80.0** | 40.0 / 40.0 | 7.3 | equal |
| abs(C) | finished | 0.0 s | 0 / 0 | 0 / 0 | 0 / 0 | | equal |
| C + 1 | refused at once | 0.0 s | | | plan 640 | | "would write about 640000000000 bytes ... its disk has 58253938688 bytes free" |
| cumsum(C, axis=1) | refused at once | 0.0 s | | | plan 2,560 | | same message, 2,560 GB |
| load | finished | 2.4 s | 0.08 / no plan | 0 | 0 | 28.5 | equal |
| save(A) | finished | 58.1 s | 0.56 / no plan | 40.3 | 40.4 | 8.2 | equal |

### Scattered

| Call | Ended | Time | Peak | Read | Written | Lowest free | Values |
|---|---|---|---|---|---|---|---|
| A[rows], half the rows | finished | 10.9 s | 20.2 / 20.2 | **16.9 / 40.3** | 0 / 0 | 5.4 | equal |
| A[:, cols], half the columns | finished | 26.6 s | 20.2 / 20.2 | 40.4 / 40.3 | 0 / 0 | 4.3 | equal |
| A[mask], a quarter true | finished | 23.9 s | 10.1 / 10.1 | 41.3 / 40.3 | 0 / 0 | 13.9 | equal |
| A[mask] = 1, band of whole rows (882) | finished | 66.4 s | **11.6 / no plan** | 47.2 | 46.5 | 3.9 | equal |
| A[::2, ::2] = 1 | finished | 105.0 s | 0.08 / no plan | 61.6 | 60.3 | 7.0 | equal |
| A[rows, cols] = V, 20M points | **stopped, 15 min** | over 900 s | 1.84 / no plan | **215.3** | 54.3 | 6.5 | |
| V[positions], 750M positions (880) | **stopped, 15 min** | over 900 s | **12.9 / no plan** | **617.3** | 0.1 | 4.3 | |
| nonzero(a) | finished | 82.6 s | 1.32 / no plan | 23.3 | 46.7 | 27.5 | equal |
| argwhere(a) | finished | 65.7 s | 0.73 / no plan | 23.3 | 46.7 | 28.0 | equal |

### Tiles

| Call | Ended | Time | Peak | Read | Written | Lowest free | Values |
|---|---|---|---|---|---|---|---|
| A.T.copy() | finished | 178.5 s | **4.91 / 0** | 43.0 / 40.3 | 40.4 / 40.3 | 5.7 | equal |
| Z = A.T; Z[...] = 1.5 (881) | **stopped, memory** | 102 s | 0.87 / no plan | 55.0 | 45.3 | 1.96 | |
| A @ v | finished | 19.7 s | **0.81 / 0.14** | **40.3 / 0** | 0 / 0 | 8.5 | equal |
| b @ b, 48,000 | finished | 584.7 s | 19.2 / 24.4 | **36.1 / 18.4** | **60.0 / 18.4** | 6.4 | equal |
| trace(A @ A) | finished | 78.1 s | 0.23 / 0.17 | **114.9 / 40.3** | 0 / 0 | 7.9 | not checked |
| K @ K, causal bits 150,000 | **stopped, 15 min** | over 900 s | 1.17 / 1.41 | 1.5 / 1.4 | 4.7 so far / 45.0 | 24.7 | |

### Slabs (factorizations, n = 54,000, 23.3 GB)

| Call | Ended | Time | Peak | Read | Written | Lowest free | Values |
|---|---|---|---|---|---|---|---|
| cholesky | finished | 180.9 s | 12.8 / 12.0 | **12.0 / 23.3** | **11.8 / 0** | 11.4 | equal |
| solve | finished | 286.9 s | 24.1 / 23.4 | 23.7 / 23.3 | 0.1 / 0 | 3.0 | equal |
| slogdet | finished | 274.9 s | 24.1 / 23.3 | 23.7 / 23.3 | 0.1 / 0 | 3.0 | not checked |
| lu | **stopped, memory** | 310 s | 24.9 so far / 23.4 | 23.7 / 23.3 | 0.8 / 0 | 1.99 | |
| inv | **stopped, memory** | 339 s | 25.7 so far / 24.4 | 23.5 / 23.3 | 0.6 so far / 23.3 | 1.96 | |

### Sweeps

| Call | Ended | Time | Peak | Read | Written | Lowest free | Values |
|---|---|---|---|---|---|---|---|
| eigvalsh(S, k=4) | **stopped, 15 min** | over 900 s | **2.23 / 0.47** | **884.5 so far / 589.8** | 0.2 / 0 | 6.3 | |

### Generate and assemble

| Call | Ended | Time | Peak | Read | Written | Lowest free | Values |
|---|---|---|---|---|---|---|---|
| eye(71000) + 1 | **stopped, memory, twice** | 9 and 13 s | 0.79 / 0 | 0 / 0 | 4.8 and 9.1 so far / 40.3 | 1.86 | |
| flip(A) | finished | 63.4 s | 0.72 / 0 | 40.3 / 40.3 | 40.4 / 40.3 | 27.6 | equal |
| concatenate([a, s]) | finished | 42.1 s | 23.6 / no plan | 46.7 | 23.4 | 5.2 | equal |
| kron | finished | 32.5 s | **7.20 / 0** | 0 / 0 | 40.4 / 40.4 | 22.0 | equal |
| arange(5e9) | finished | 35.0 s | 0.76 / no plan | 0 | 40.0 | 28.2 | equal |
| eye | finished | 0.0 s | 0 | 0 | 0 | | equal |

Bytes for stopped calls run up to the moment of the stop. Whether a call stopped at 2 GB free would have recovered or frozen the machine is not known.
