# Roadmap

What PyCauset is for, release by release. For contributors, the detailed plans are in the
repository's `documentation/dev/` folder: `R2.md` is the plan for Release 2, `R1.md` the record
of Release 1.

## Release 1: the engine (in progress)

"NumPy for causal sets": a NumPy-like matrix engine whose structure classes (bit-packed
causal matrices, triangular, symmetric, antisymmetric, Hermitian, diagonal, identity, vectors)
exist for every dtype that suits them, with NumPy as the reference for every value and dtype.

In scope:

- Every operation for every dtype, structure and view, checked against NumPy (the operation
  atlas: about 70,000 combinations computed and compared, 0 wrong).
- Linear algebra through LAPACK with NumPy's conventions, and the largest eigenvalues and
  eigenvectors of a matrix through matrix-vector products only (`pc.eigh(M, k=...)`, a block
  Krylov solver), so the matrix can be larger than RAM.
- Storage in RAM or memory-mapped files (decided when an object is made, by size and free
  RAM), and `.pycauset` snapshots. Long calls stop on Ctrl-C and show their progress; PyCauset
  leaves memory free for the rest of the machine (`pc.set_memory_reserve`, and the operating
  system's own memory-pressure signal); on Windows large files are read with direct reads.
- Causal sets: `pc.causet` (a sprinkle into the d-dimensional Minkowski diamond, or a causal
  matrix: the strict relation, naturally labelled), the order methods (links, chains, layers,
  intervals, past / future), Myrheim-Meyer, synthetic orders, save / load, and the
  Pauli-Jordan matrix (`pc.pauli_jordan`) with its eigendecomposition.
- Lightweight plots: `pc.plot` (the Hasse diagram), `pc.plot_embedding`,
  `pc.plot_causal_matrix`.

Number types come in two tiers. The fast tier (bool, int8-int64, float32, float64,
complex64, complex128) is optimized and held to NumPy's speed. The storage tier (unsigned
integers, float16, complex32) stores data compactly and computes through a fast-tier type:
correct, not tuned.

The R1 workloads, which must beat NumPy: building and analysing causal orders (sprinkling,
links, path and chain counts, intervals, longest chains, layers, dimension estimators) and the
Pauli-Jordan matrix with its eigendecomposition. Causal sets bigger than RAM are the headline:
`BENCHMARKS.md` ("Bigger than RAM") states what was measured at a million elements.

Done:

- Correctness: the atlas has no wrong cell over all 15 dtypes; the test suites pass on Linux
  and Windows, and under the address and undefined-behaviour sanitizers.
- Speed: every fast-tier operation's median is at least 0.9x NumPy on Linux and Windows. The
  workloads are ahead of NumPy on the Windows machine in every row; on the Linux VM in 38 of
  42 (the complex128 full spectrum is at parity, the Pauli-Jordan product at n = 1,000 below).
- Out of core: a causal set of 10^6 elements (62.5 GB) measured on a 32 GB machine.
- The build: a fifth of its former size, under a third of its former compile time.
- Installs: the wheels build and pass the suites on Linux and Windows in CI.
- Added during Release 1: the block eigensolver and top-k eigenvectors, direct reads on Windows,
  memory safety (shown on Linux and Windows, up to a 2,000,000-element set), Ctrl-C and
  progress for every long call, `pc.pauli_jordan`, `pc.array`, `pc.causet(C)`, `pc.plot`,
  booleans printing as 1 / 0.

Still open before the release:

- Testing beyond the project's own tests: independent trials, random programs against NumPy,
  values at large sizes, and the author's own use; the top-k eigensolver tested and timed
  until robust.
- A full eigendecomposition that does not fit in RAM raises up front, with the memory it needs
  (decided, not built yet; the top-k solver is the route past RAM).
- Element access, iteration, indexing and saving timed at causal-set sizes, with their numbers
  in `BENCHMARKS.md`; the memory-safety speed comparison at full speed.
- A pass over all the documentation, this page included, and a check of the repository's health.
- The release itself: the wheels uploaded to PyPI.

The top-k eigensolver was the last feature: nothing more is added to Release 1.

## Release 2: causal-set physics at scale (planning)

Release 2 turns the engine into a tool for causal-set physics. Nothing on this list is
started before Release 1 is out.

**Causal sets held as coordinates.** A sprinkled causal set keeps its points (32 MB at a
million elements in 4D, where its causal matrix is 62.5 GB of bits) and computes its relations
from them when an operation needs them, instead of storing the matrix: what puts ten million
elements within reach. In 2D a product with the causal matrix becomes a sweep over sorted
points (O(n log n), no n² at all); in 4D the relation is tested per pair on the fly, possibly on
a GPU; the links from coordinates are the hardest part. Orders that do not come from
coordinates keep the bit matrix.

**A new operator layer** behind every structure, dtype and view, in place of today's many
special cases: one abstraction for anything that multiplies blocks of vectors (stored
matrices, closures such as `C - C.T`, coordinate operators, lazy products).

**Element-wise math functions** (a must): `np.exp(M)`, `np.log(M)`, `np.sqrt(M)`, `abs(M)`,
`M ** k` and the trigonometric family on every class, dtype and view, with NumPy's values and
dtypes. In Release 1 they raise `TypeError` (convert first: `pc.matrix(np.exp(np.asarray(M)))`,
dense and in RAM). A function that keeps 0 at 0 (`abs`, `sqrt`, `sin`, powers) keeps the
matrix's class; one that does not (`exp`, `log`, `cos`) gives a dense result.

**Eigenvectors and spectra beyond RAM.** Release 1 gives the top-k eigenpairs of a matrix of
any size; past RAM, the full spectrum needs an out-of-core dense solver (up to about 10^5 to
2·10^5 elements) or the spectral density from matrix-vector passes (any size): to decide.
Structures that know their symmetry (lattices, product orders) should warn before a top-k solve
that can return a repeated eigenvalue fewer times than it occurs.

**A causal set is a poset.** `pc.causet` takes a causal matrix or a poset; sprinkling belongs
to the spacetime (`st.sprinkle(...)`); any labelling is converted to a natural one before
computing; a short text form for writing an order by hand (such as `"A<B, B<C"`); a drawing
tool that shows the order as it is drawn and saves a `.pycauset` file; export to other
causal-set tools. Today `pycauset.synthetic.poset` takes a list of index pairs whose labels
must already be in a compatible order. Later, perhaps: overlays of an embedding on a Hasse
diagram, and a web viewer for `.pycauset` files.

**Long computations:** Ctrl-C with a choice (stop and discard, or stop and keep the work so that
running the same script again continues), and resuming a long file-backed computation after a
shutdown.

**Physics on causal sets:** fields (retarded and advanced propagators as tuned workloads, the
Sorkin-Johnston vacuum and entanglement entropy), a spacetime library beyond flat Minkowski
(curved and user-defined spacetimes) and large propagator experiments. The code and its design
documents are in `experimental/physics/` in the repository.

## Later

Not yet placed in a release:

- A real skew-symmetric solver for the Pauli-Jordan matrix (half the memory of the complex
  Hermitian route, about twice as fast); block Arnoldi for non-symmetric matrices.
- Direct reads on Linux, several drives read at once, compressed bit rows on disk; a faster
  save.
- Linear algebra past RAM, proven and checked (Release 3): `solve`, `lu`, `qr`, `cholesky`, `det` and
  the rest on matrices larger than memory; today the eigenvalue routines are.
- `diagonal` as a view (NumPy's is one; PyCauset's is a copy).
- AVX-512 kernels: on CPUs with AVX-512 some matrix-vector products, comparisons and norms
  are below NumPy at n = 1,024.
- Speed for the storage-tier dtypes.
- macOS (not supported in Release 1: no wheels, no CI job).
- Actions and the d'Alembertian, random walks and the spectral dimension; a release about
  visualization.
- GPU (CUDA) acceleration, in Release 2 or later: the device code is parked in
  `experimental/cuda/`; before it returns, GPU failures must raise instead of printing and
  falling back.
