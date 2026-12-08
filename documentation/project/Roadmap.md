# Roadmap

What PyCauset is for, release by release. What Release 1 is, its definition of done and the
work queue are in `review/R1.md` (it governs; the current state is `review/NEXT.md`, the
history `review/LOG.md`); this page is the summary.

## Release 1: the engine (in progress)

"NumPy for causal sets": a NumPy-like matrix engine whose structure classes (bit-packed
causal matrices, triangular, symmetric, Hermitian, diagonal, identity) exist for every dtype,
with NumPy as the reference for every value and dtype.

In scope:

- Every operation for every dtype, structure and view, checked against NumPy (the operation
  atlas: about 66,000 combinations computed and compared, 0 wrong).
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

Done (the checklist is `review/R1.md` §5): the two tiers, the causal-set benchmark
(`benchmarks/causal.py`, tables in `BENCHMARKS.md`), the out-of-core measurements and memory
strategy (a causal set of 10^6 elements, 62.5 GB, measured on a 32 GB machine; write-behind,
part of a large matrix kept resident in RAM), readable code comments, clean installs from the
wheels. Still open before the release: a last green sanitizer run, the per-operation speed
gate on Linux (it holds on Windows), the build's size and time read on Windows, and the pass
over this documentation that checks every claim against the code.
Nothing new is added to R1.

## Release 2: physics on causal sets (parked)

Fields on causal sets (retarded and advanced propagators as tuned workloads, the
Sorkin-Johnston vacuum and entanglement entropy), a spacetime library beyond flat Minkowski (curved and user-defined
spacetimes) and large propagator experiments. The code and its design documents are in
`experimental/physics/` (plans in `experimental/physics/docs/plans/`); they come back into the
package after Release 1.

**Causal sets held as coordinates, and a new operator layer** (maintainer, 2026-12-07): a
sprinkled causal set keeps its points (32 MB at a million elements in 4D, where its causal
matrix is 62.5 GB of bits) and computes its causal relations from them when needed, which is
what puts ten million elements within reach; and one operator layer behind every structure,
dtype and view, in place of today's many special cases. Planning notes: `review/R2.md`.

**Element-wise math functions** (maintainer, 2026-12-08: a must): `np.exp(M)`, `np.log(M)`,
`np.sqrt(M)`, `abs(M)`, `M ** k` and the trigonometric family on every class, dtype and view,
with NumPy's values and dtypes. In Release 1 they raise `TypeError` (convert first:
`pc.matrix(np.exp(np.asarray(M)))`, dense and in RAM). A function that keeps 0 at 0 (`abs`,
`sqrt`, `sin`, powers) keeps the matrix's class; one that does not (`exp`, `log`, `cos`) gives
a dense result.

**A poset builder** (maintainer, 2026-12-05; design first, nothing built yet): creating a
causal set by hand, element by element and relation by relation ("A is in the causal past of
B"), in a notation that is quick to write and read. Today `pycauset.synthetic.poset` takes a
list of index pairs whose labels must already be in a compatible order; the builder should
take named elements in any order, close the relations transitively, refuse a cycle with a
message that names it, and give back a `CausalSet`. Open: the notation itself (chained
comparisons such as `a < b < c`, a small text form such as `"a<b, a<c, b<d"`, or a
Hasse-diagram description).

## Later

The list is `review/R1.md` §7; nothing on it is started before Release 1 is out.

- Out-of-core eigenvalues with several vectors per pass over the matrix (a block Krylov
  solver), and a real skew-symmetric solver for the Pauli-Jordan matrix (half the memory).
- A read path without memory mapping (the mapping caps the disk below its rated speed).
- `diagonal` as a view; resuming a long file-backed computation after a shutdown.
- macOS (not supported in Release 1: no wheels, no CI job).
- Speed for the storage-tier dtypes.
- A release about visualization.
- GPU (CUDA) acceleration: the device code is parked in `experimental/cuda/`; before it
  returns, GPU failures must raise instead of printing and falling back.
