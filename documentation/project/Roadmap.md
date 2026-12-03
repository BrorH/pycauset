# Roadmap

What PyCauset is for, release by release. The working plan with every task and its status is
the review workspace (`review/PLAN.md`; findings in `review/FINDINGS.md`); this page is the
summary.

## Release 1: the engine (in progress)

"NumPy for causal sets": a NumPy-like matrix engine whose structure classes (bit-packed
causal matrices, triangular, symmetric, Hermitian, diagonal, identity) exist for every dtype,
with NumPy as the reference for every value and dtype.

In scope:

- Every operation for every dtype, structure and view, checked against NumPy (the operation
  atlas: about 70,000 combinations computed and compared, 0 wrong).
- Linear algebra through LAPACK with NumPy's conventions.
- Storage in RAM or memory-mapped files (decided when an object is made, by size and free
  RAM), and `.pycauset` snapshots.
- Causal sets: `pc.causet`, sprinkling into the d-dimensional Minkowski diamond, the order
  methods (links, chains, layers, intervals, past / future), Myrheim-Meyer, synthetic orders,
  save / load.
- Lightweight plots (`pc.vis`).

Number types come in two tiers. The fast tier (bool, int8-int64, float32, float64,
complex64, complex128) is optimized and held to NumPy's speed. The storage tier (unsigned
integers, float16, complex32) stores data compactly and computes through a fast-tier type:
correct, not tuned.

The R1 workloads, which must beat NumPy: building and analysing causal orders (sprinkling,
links, path and chain counts, intervals, longest chains, layers, dimension estimators) and the
Pauli-Jordan matrix with its eigendecomposition. Causal sets bigger than RAM are the headline;
the claim will state exactly which operations were measured at which sizes.

Still to do before the release (the checklist is `review/R1.md`): the fast tier at NumPy
speed, a causal-set benchmark, the two-tier build (smaller and faster to compile), the
out-of-core measurements and memory strategy (the disk read at its rated speed, part of a large
matrix kept resident in RAM, fewer passes for the eigensolver), readable code comments, and docs
whose claims are re-measured.
Nothing new is added to R1.

## Release 2: physics on causal sets (parked)

Fields on causal sets (retarded and advanced propagators as tuned workloads, the
Sorkin-Johnston vacuum and entanglement entropy), a spacetime library beyond flat Minkowski (curved and user-defined
spacetimes) and large propagator experiments. The code and its design documents are in
`experimental/physics/` (plans in `experimental/physics/docs/plans/`); they come back into the
package after Release 1.

## Later

- Out-of-core eigenvalues with several vectors per pass over the matrix (a block Krylov
  solver), and a real skew-symmetric solver for the Pauli-Jordan matrix (half the memory).
- A release about visualization.
- GPU (CUDA) acceleration: the device code is parked in `experimental/cuda/`; before it
  returns, GPU failures must raise instead of printing and falling back (review F-116).
- Out-of-core benchmarks on a real disk at sizes far beyond RAM.
