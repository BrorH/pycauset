# API Reference

Every public name of PyCauset, grouped by what it does, each with one line. Follow a name to
its page for the signature, the parameters, what it returns for each structure, the errors, a
runnable example and the names next to it. The guides explain the ideas behind them; this page
is the map.

Two conventions run through the whole reference:

- **NumPy's names and semantics.** Where NumPy has a function, PyCauset uses its name, its
  arguments and its result dtype (`pc.linalg`-style functions live at the top level:
  [`pc.eigh`](functions/pycauset.eigh.md), not `pc.linalg.eigh`). The few deliberate differences are listed in
  [[guides/Differences from NumPy.md|Differences from NumPy]].
- **The class is the structure.** A function returns the class its result's structure allows:
  the inverse of a `DiagonalMatrix` is a `DiagonalMatrix`, `C @ C` of a causal matrix is an
  integer `TriangularMatrix`. Each function page says what comes out for each class.

```pycon
>>> import pycauset as pc
>>> S = pc.symmetric([ [2.0, 1.0], [1.0, 2.0] ])
>>> S
SymmetricMatrix([[2., 1.],
                 [1., 2.]], dtype=float64)
>>> pc.eigvalsh(S)
DenseVector([1., 3.], dtype=float64)
>>> pc.inv(pc.diag([2.0, 4.0]))
DiagonalMatrix([[0.5 , 0.  ],
                [0.  , 0.25]], dtype=float64)
>>> c = pc.causet(500, seed=42)
>>> round(c.myrheim_meyer_dimension(), 2)
2.04
```

```mermaid
flowchart LR
    pc["pycauset"] --> make["Creation<br/>matrix, zeros, symmetric, causal_matrix ..."]
    pc --> cls["Structure classes<br/>DenseMatrix, TriangularMatrix, ..."]
    pc --> la["Linear algebra<br/>matmul, solve, inv, eigh, svd ..."]
    pc --> io["Files and NumPy<br/>save, load, to_numpy ..."]
    pc --> st["Storage and threads<br/>memory threshold, reserve, progress"]
    pc --> cs["Causal sets<br/>causet, CausalSet, spacetime, synthetic, vis"]
    make --> cls
    cls --> la
    cs -->|"c.C is a TriangularMatrix"| la
```

## Creating matrices and vectors

From data:

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.matrix.md|matrix]] | A matrix from 2-D data (a `DenseMatrix`), or a `BlockMatrix` from a grid of matrices. |
| [[docs/functions/pycauset.vector.md|vector]] | A `DenseVector` from 1-D data. |
| [[docs/functions/pycauset.array.md|array]] | A vector or a matrix, chosen by the data's dimension (NumPy's `np.array`). |
| [[docs/functions/pycauset.asarray.md|asarray]] | The same under NumPy's `asarray` name; a PyCauset object comes back as it is. |

By shape:

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.zeros.md|zeros]] | A matrix (`shape` a pair) or vector (`shape` an int) of zeros. |
| [[docs/functions/pycauset.ones.md|ones]] | The same, filled with ones. |
| [[docs/functions/pycauset.empty.md|empty]] | The same, elements not set. |
| [[docs/functions/pycauset.identity.md|identity]] | An `IdentityMatrix`, square or rectangular, or shaped like a given matrix. Nothing stored. |
| [[docs/functions/pycauset.I.md|I]] | The `IdentityMatrix` class under a short name: [`pc.I(n)`](functions/pycauset.I.md). |

With a structure (the class is chosen by the constructor, never guessed from the values):

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.symmetric.md|symmetric]] | A `SymmetricMatrix`: `A == A.T`, the upper triangle stored. |
| [[docs/functions/pycauset.antisymmetric.md|antisymmetric]] | An `AntiSymmetricMatrix`: `A == -A.T`. |
| [[docs/functions/pycauset.hermitian.md|hermitian]] | A `HermitianMatrix`: `A == A.conj().T`, complex dtypes. |
| [[docs/functions/pycauset.diag.md|diag]] | A `DiagonalMatrix` from a vector, or the diagonal of a matrix (NumPy's `diag`). |
| [[docs/functions/pycauset.causal_matrix.md|causal_matrix]] | A bit-packed, strictly upper triangular `bool` `TriangularMatrix`: random, empty or from data. |
| `DenseMatrix.random(rows, cols, p, seed)` | A random `bool` matrix ([[docs/classes/matrix/pycauset.DenseMatrix.md|DenseMatrix]]). |
| `TriangularMatrix.random(n, p, seed)` | A random causal matrix ([[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]]). |
| `SymmetricMatrix.from_triangular(T)` | The symmetric matrix with the upper triangle of `T`; also on `HermitianMatrix` and `SkewHermitianMatrix`. |

## Structure classes

Each class stores only what its kind of matrix needs, so a matrix of the right class takes less
memory and its operations are faster: a diagonal matrix of order n stores n numbers, not n x n.
The constructors under [Creating matrices and vectors](#creating-matrices-and-vectors) pick the
class; the element type is the `dtype` attribute. The
[[docs/classes/matrix/index.md|matrix class index]] has the table of which dtypes each class
takes and how many bytes it stores.

| class | stores |
| :-- | :-- |
| [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]] | The base class: attributes, indexing, operators and methods every matrix has. |
| [[docs/classes/matrix/pycauset.DenseMatrix.md|DenseMatrix]] | Every element, any `rows x cols`. |
| [[docs/classes/matrix/pycauset.TriangularMatrix.md|TriangularMatrix]] | The upper triangle, with or without the diagonal. A causal matrix is a `bool` one: 1 bit per element. |
| [[docs/classes/matrix/pycauset.SymmetricMatrix.md|SymmetricMatrix]] | The upper triangle of `A == A.T`. |
| [[docs/classes/matrix/pycauset.AntiSymmetricMatrix.md|AntiSymmetricMatrix]] | The strict upper triangle of `A == -A.T`. |
| [[docs/classes/matrix/pycauset.HermitianMatrix.md|HermitianMatrix]] | The upper triangle of `A == A.conj().T` (complex). |
| [[docs/classes/matrix/pycauset.SkewHermitianMatrix.md|SkewHermitianMatrix]] | The upper triangle of `A == -A.conj().T` (complex). |
| [[docs/classes/matrix/pycauset.DiagonalMatrix.md|DiagonalMatrix]] | The diagonal. |
| [[docs/classes/matrix/pycauset.IdentityMatrix.md|IdentityMatrix]] | Nothing: the identity, times a factor at most. |
| [[docs/classes/matrix/pycauset.BlockMatrix.md|BlockMatrix]] | A grid of other matrices, never assembled (experimental). |
| [[docs/classes/vector/pycauset.VectorBase.md|VectorBase]] | The base class of vectors. |
| [[docs/classes/vector/pycauset.DenseVector.md|DenseVector]] | Every element of a vector. |
| [[docs/classes/vector/pycauset.UnitVector.md|UnitVector]] | The basis vector `e_k`: nothing stored. |

### Attributes and methods of every matrix

All on [[docs/classes/matrix/pycauset.MatrixBase.md|MatrixBase]] (vectors have the same ones,
[[docs/classes/vector/pycauset.VectorBase.md|VectorBase]]):

| name | what it does |
| :-- | :-- |
| `A.shape`, `A.size`, `A.ndim`, `A.dtype` | NumPy's attributes. |
| `A.T`, `A.H`, `A.conj()` | Transpose, conjugate transpose, conjugate: O(1) views, no copy. |
| `A[i, j]`, `A[0:2, 1:3]`, `A[A > 0]` | NumPy's indexing for reading and writing; a principal window keeps the structure. |
| `A.astype(dtype)`, `A.copy()` | A converted or independent copy, the class kept where the dtype allows. |
| `A.sum(axis)`, `A.mean(axis)`, `A.max()`, `A.min()`, `A.any()`, `A.all()` | NumPy's reductions. |
| `A.trace()`, `A.diagonal(offset)`, `A.dot(B)`, `A.tolist()` | As NumPy's methods. |
| `A.is_lazy`, `A.scalar`, `A.is_transposed()`, `A.is_conjugated()` | Whether the values are computed on read, and the view's factor and flags. |
| `A.value_bounds` | The exact smallest and largest element, kept with the matrix ([[guides/Value Bounds.md|Value Bounds]]). |
| `A.backing_file`, `A.is_temporary`, `A.seed`, `A.close()`, `A.save(path)` | Where the storage lives, the random seed, releasing and saving it. |

### dtypes

Pass a string or one of the module's tokens: `dtype="float32"` and `dtype=pc.float32` are the
same, and NumPy's dtypes work too (`np.float32`).

| token | element |
| :-- | :-- |
| [`pc.bool`](functions/pycauset.bool.md) (`pc.bool_`, `pc.bit`) | A bit: 1/8 byte in dense and triangular matrices and vectors. |
| `pc.int8`, `pc.int16`, `pc.int32`, `pc.int64` (`pc.int_`) | Signed integers. |
| `pc.uint8`, `pc.uint16`, `pc.uint32`, `pc.uint64` | Unsigned integers. |
| `pc.float16`, `pc.float32`, `pc.float64` | IEEE floats. |
| `pc.complex_float16`, `pc.complex_float32` (`pc.complex64`), `pc.complex_float64` (`pc.complex128`) | Complex numbers; `complex_float16` has no NumPy equivalent and exports as `complex64`. |

## Element-wise arithmetic and comparisons

The operators `+ - * /` and the comparisons work on every class, with NumPy's broadcasting
against matrices, vectors, NumPy arrays and scalars. The functions are their named forms.

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.add.md|add]] | `a + b`. |
| [[docs/functions/pycauset.subtract.md|subtract]] | `a - b`; integers never wrap (a uint8 difference that can go negative is int16). |
| [[docs/functions/pycauset.multiply.md|multiply]] | `a * b`, element by element (not the matrix product). |
| [[docs/functions/pycauset.divide.md|divide]] | `a / b`; integers give a float. |
| `==`, `!=`, `<`, `<=`, `>`, `>=` | Element-wise comparisons: a `bool` matrix. |
| `-A`, `scalar * A` | Lazy views: a factor on the same storage. |

## Bitwise and logical operations

On `bool` matrices these are the logical operations, 64 elements per machine word; on integers
they act bit by bit. A float operand raises `TypeError`.

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.bitwise_and.md|bitwise_and]] | `a & b`. |
| [[docs/functions/pycauset.bitwise_or.md|bitwise_or]] | `a \| b`. |
| [[docs/functions/pycauset.bitwise_xor.md|bitwise_xor]] | `a ^ b`. |
| [[docs/functions/pycauset.bitwise_not.md|bitwise_not]] | `~a`. |
| [[docs/functions/pycauset.invert.md|invert]] | NumPy's name for `bitwise_not` (not the matrix inverse: that is `inv`). |
| [[docs/functions/pycauset.bitwise_nand.md|bitwise_nand]] | `~(a & b)` in one pass. No NumPy equivalent. |
| [[docs/functions/pycauset.bitwise_nor.md|bitwise_nor]] | `~(a \| b)` in one pass. No NumPy equivalent. |
| [[docs/functions/pycauset.bitwise_xnor.md|bitwise_xnor]] | `~(a ^ b)` in one pass. No NumPy equivalent. |

## Products

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.matmul.md|matmul]] | `a @ b`, the kernel chosen by structure and dtype; lazy until a value is needed. |
| [[docs/functions/pycauset.dot.md|dot]] | NumPy's `dot`: the inner product of two vectors, otherwise the matrix product. |
| [[docs/functions/pycauset.vecdot.md|vecdot]] | The conjugate dot product `sum(conj(a) * b)` of two vectors. |
| [[docs/functions/pycauset.outer.md|outer]] | The outer product of two vectors. |
| [[docs/functions/pycauset.cross.md|cross]] | The cross product of two 3-vectors. |
| [[docs/functions/pycauset.matrix_power.md|matrix_power]] | `a^n` for an integer `n`, by repeated squaring. |
| [[docs/functions/pycauset.compute_k.md|compute_k]] | `K = C (aI + C)^-1` for a causal matrix, without forming the inverse. |

## Solving and inverting

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.solve.md|solve]] | The solution of `a @ x = b`; a triangular or diagonal `a` takes the short route. |
| [[docs/functions/pycauset.solve_triangular.md|solve_triangular]] | One triangular solve, for a triangular, diagonal or identity `a`. |
| [[docs/functions/pycauset.lstsq.md|lstsq]] | The least-squares solution of an over- or underdetermined system. |
| [[docs/functions/pycauset.inv.md|inv]] | The inverse; diagonal and triangular matrices keep their class. |
| [[docs/functions/pycauset.pinv.md|pinv]] | The Moore-Penrose pseudoinverse. |
| [[docs/functions/pycauset.det.md|det]], [[docs/functions/pycauset.determinant.md|determinant]] | The determinant (two names for one function). |
| [[docs/functions/pycauset.slogdet.md|slogdet]] | The sign and the log of the absolute determinant, which does not overflow. |

## Decompositions

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.lu.md|lu]] | `a = P L U` with partial pivoting (SciPy's `linalg.lu`; NumPy has none). |
| [[docs/functions/pycauset.qr.md|qr]] | `a = Q R`. |
| [[docs/functions/pycauset.cholesky.md|cholesky]] | The lower factor `L` of `a = L L^H` for a positive-definite matrix. |
| [[docs/functions/pycauset.svd.md|svd]] | `a = U diag(S) Vh`. |
| [[docs/functions/pycauset.svdvals.md|svdvals]] | The singular values alone, descending. |

## Eigenvalues

Without `k`, `eigvalsh`, `eigh`, `eigvals` and `eig` return the whole spectrum, as NumPy, and
the matrix must fit in RAM. With `k=` they return only the `k` eigenvalues of largest magnitude,
much faster, and without copying the matrix, so it can be a file larger than RAM. The [[guides/Linear Algebra Operations.md|Linear Algebra Operations]] guide says which
solver runs when.

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.eigvalsh.md|eigvalsh]] | Eigenvalues of a symmetric or Hermitian matrix, ascending; `k=` for the top `k`. |
| [[docs/functions/pycauset.eigh.md|eigh]] | The same with the eigenvectors. |
| [[docs/functions/pycauset.eigvals.md|eigvals]] | Eigenvalues of a general square matrix (complex); `k=` for the top `k`. |
| [[docs/functions/pycauset.eig.md|eig]] | The same with the right eigenvectors. |
| [[docs/functions/pycauset.eigvals_skew.md|eigvals_skew]] | The `k` largest eigenvalues of a real skew-symmetric matrix (purely imaginary pairs). |
| [[docs/functions/pycauset.eig_skew.md|eig_skew]] | The same with the eigenvectors. |
| [[docs/functions/pycauset.eigvals_arnoldi.md|eigvals_arnoldi]] | The `k` largest eigenvalues of a real square matrix, through products with vectors only (the matrix is never copied). |

## Norms, numbers and reductions

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.norm.md|norm]] | Vector and matrix norms, NumPy's `ord` values. |
| [[docs/functions/pycauset.cond.md|cond]] | The condition number. |
| [[docs/functions/pycauset.matrix_rank.md|matrix_rank]], [[docs/functions/pycauset.rank.md|rank]] | The numerical rank (two names for one function). |
| [[docs/functions/pycauset.trace.md|trace]] | The sum of the diagonal. |
| [[docs/functions/pycauset.diagonal.md|diagonal]] | The diagonal (or an off-diagonal) as a vector. |
| [[docs/functions/pycauset.sum.md|sum]] | The sum of all elements, or of each row or column. |
| [[docs/functions/pycauset.max.md|max]], [[docs/functions/pycauset.min.md|min]] | The largest and smallest element (also `A.max()`, `A.min()`). |

## Lazy evaluation

Products, scalings, transposes, conjugates and some differences (`C - C.T`) are recipes or
views until a value is read, so writing `A.dot(B)` is instant and the work happens when you
first use the result; a sum or trace of a product reads only what it needs.
[[guides/Lazy Evaluation.md|Lazy Evaluation]] explains where that moves the time.

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.materialize.md|materialize]] | Compute a lazy result, or write a view out, and store the values. |
| `A.is_lazy` | Whether `A`'s values are computed when read. |
| [[docs/classes/core/pycauset.StaleThunkError.md|StaleThunkError]] | A lazy block result read after one of its inputs was written. |

## NumPy interoperability

`np.asarray(A)` works on every matrix and vector, and NumPy arrays are accepted wherever a
matrix is. [[guides/Numpy Integration.md|Numpy Integration]] covers the details.

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.to_numpy.md|to_numpy]] | A new NumPy array with the values, through the size guard. |
| [[docs/functions/pycauset.asarray.md|asarray]], [[docs/functions/pycauset.array.md|array]] | A PyCauset object from a NumPy array (or nested lists). |
| [[docs/functions/pycauset.set_export_max_bytes.md|set_export_max_bytes]] | The largest export to NumPy, so a 60 GB matrix is not copied into RAM by accident. |

## Files

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.save.md|save]] | Write a matrix, vector, block matrix or causal set to a `.pycauset` file. |
| [[docs/functions/pycauset.load.md|load]] | Open a `.pycauset` file: memory-mapped in milliseconds, its checksum verified with `verify=True`. |
| [[docs/functions/pycauset.save_npy.md|save_npy]], [[docs/functions/pycauset.save_npz.md|save_npz]] | Export to NumPy's `.npy` and `.npz` formats. |
| [[docs/functions/pycauset.load_npy.md|load_npy]], [[docs/functions/pycauset.load_npz.md|load_npz]] | Import them. |
| [[docs/functions/pycauset.convert_file.md|convert_file]] | Convert a file between `.pycauset`, `.npy` and `.npz`. |

The [[guides/Saving and Loading Data.md|Saving and Loading Data]] guide and
[[guides/The PyCauset File Format.md|The PyCauset File Format]] describe what a file holds.

## Storage, memory and threads

Small objects live in RAM, large ones in memory-mapped files; these settings move the line and
say where the files go. [[guides/Storage and Memory.md|Storage and Memory]] explains the model.

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.set_memory_threshold.md|set_memory_threshold]], [[docs/functions/pycauset.get_memory_threshold.md|get_memory_threshold]] | The size from which new objects live in files. |
| [[docs/functions/pycauset.set_backing_dir.md|set_backing_dir]] | The directory of those files. |
| [[docs/functions/pycauset.set_memory_reserve.md|set_memory_reserve]], [[docs/functions/pycauset.get_memory_reserve.md|get_memory_reserve]] | RAM PyCauset leaves free for the rest of the machine. |
| [[docs/functions/pycauset.set_memory_pool.md|set_memory_pool]], [[docs/functions/pycauset.get_memory_pool.md|get_memory_pool]] | How much freed result storage is kept for reuse. |
| [[docs/functions/pycauset.set_num_threads.md|set_num_threads]], [[docs/functions/pycauset.get_num_threads.md|get_num_threads]] | One thread budget for PyCauset's pool and OpenBLAS. |
| [[docs/functions/pycauset.set_progress.md|set_progress]] | The progress line of long calls on stderr. |

## Diagnostics and printing

| name | what it does |
| :-- | :-- |
| [[docs/parameters/pycauset.debug_mode.md|debug_mode]] | `pc.debug_mode = True` prints each call's operands and wall time. |
| [[docs/functions/pycauset.set_io_trace.md|set_io_trace]] | Record what each call read and wrote. |
| [[docs/functions/pycauset.last_io_trace.md|last_io_trace]] | The record of the last traced call. |
| [[docs/functions/pycauset.clear_io_traces.md|clear_io_traces]] | Forget the records. |
| [[docs/functions/pycauset.set_order_route.md|set_order_route]] | Force how sets of stored points are read (points, rows, bits), for tests and benchmarks. |
| [[docs/functions/pycauset.set_bool_print.md|set_bool_print]], [[docs/functions/pycauset.get_bool_print.md|get_bool_print]] | Print bool matrices as 1 / 0 or as a grid of blocks. |

## Causal sets

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.causet.md|causet]] | A causal set: sprinkled into a spacetime region, or from a causal matrix. |
| [[docs/functions/pycauset.draw.md|draw]] | Draw a small causal set in the browser and get it back (the causal set builder). |
| [[docs/functions/pycauset.natural_labelling.md|natural_labelling]] | Relabel an order given in any labelling to natural labelling, for `causet`. |
| [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]] | The class: the causal matrix `c.C` plus the spacetime and seed it came from. |
| [[docs/functions/pycauset.pauli_jordan.md|pauli_jordan]] | The Pauli-Jordan matrix `iΔ` of a causal set, a lazy view over its bits. |
| [[docs/functions/pycauset.compute_k.md|compute_k]] | `K = C (aI + C)^-1`, by back substitution over the bits of `C`. |

Methods of a causal set `c` (all on the [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]] page):

| name | what it does |
| :-- | :-- |
| `c.C`, `c.causal_matrix` | The causal matrix: `C[i, j]` is `True` when `i` precedes `j`. |
| `c.L`, `c.links()` | The link (Hasse) matrix, the transitive reduction. |
| `c.n`, `c.density`, `c.spacetime`, `c.seed` | Size, sprinkling density, region and seed. |
| `c.past(x)`, `c.future(x)`, `c.interval(x, y)` | Elements before `x`, after `x`, and between `x` and `y`. |
| `c.longest_chain()`, `c.layers()` | A longest chain, and the elements ranked by the longest chain below them. |
| `c.is_chain(e)`, `c.is_antichain(e)` | Whether given elements are pairwise related, or pairwise unrelated. |
| `c.relation_fraction()`, `c.myrheim_meyer_dimension()` | The fraction of related pairs, and the dimension it implies. |
| `c.coordinates()` | The sprinkled points, regenerated from the seed. |
| `c.validate()` | Check that the order is a strict partial order. |
| `c.save(path)`, `CausalSet.load(path)` | The `.pycauset` file. |

## Spacetimes

| name | what it does |
| :-- | :-- |
| [[docs/classes/spacetime/pycauset.spacetime.md|spacetime]] | The module of regions to sprinkle into. |
| [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|spacetime.MinkowskiDiamond]] | The causal diamond in `d`-dimensional Minkowski space. |
| [[docs/classes/spacetime/pycauset.spacetime.DeSitter.md|spacetime.DeSitter]] | de Sitter's flat patch on a diamond of its conformal chart. |
| [[docs/classes/spacetime/pycauset.spacetime.FLRW.md|spacetime.FLRW]] | Flat FLRW, a = t^p, on a diamond of its conformal chart. |
| [[docs/classes/spacetime/pycauset.spacetime.KOrder.md|spacetime.KOrder]] | The unit cube under the dominance order: random k-orders. |

## Synthetic orders

Causal sets built as orders, without a spacetime ([[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]).

| name | what it does |
| :-- | :-- |
| `synthetic.chain(n)` | The total order. |
| `synthetic.antichain(n)` | No relations. |
| `synthetic.transitive_percolation(p, n, seed)` | Random relations with probability `p`, then transitively closed. |
| `synthetic.random_dag_order(p, n, seed)` | Another name for `transitive_percolation`. |
| `synthetic.product_order(dims)` | The grid poset, a product of chains. |
| `synthetic.poset(relations, n)` | An order from explicit `(i, j)` pairs, transitively closed. |

## Visualization

Plotly figures of a causal set ([[guides/Visualization.md|Visualization]]); also methods of
`CausalSet` and functions of [[docs/pycauset.vis/index.md|pycauset.vis]].

| name | what it does |
| :-- | :-- |
| [[docs/functions/pycauset.plot.md|plot]] | The Hasse diagram (the same as `plot_hasse`). |
| [[docs/functions/pycauset.plot_hasse.md|plot_hasse]] | The elements at their coordinates (or in layers), lines between links. |
| [[docs/functions/pycauset.plot_embedding.md|plot_embedding]] | The elements at their spacetime coordinates. |
| [[docs/functions/pycauset.plot_causal_matrix.md|plot_causal_matrix]] | The causal matrix as a heatmap. |
| [[docs/functions/pycauset.show.md|show]] | Plot and open the figure in the browser. |

## Warnings and errors

PyCauset raises Python's own exceptions where they fit (`ValueError` for a wrong shape or value,
`TypeError` for a wrong type or a dtype a structure cannot hold, `MemoryError` with the bytes
needed, `KeyboardInterrupt` when Ctrl-C stops a long call) and one of its own:

| name | what it is |
| :-- | :-- |
| [[docs/classes/core/pycauset.PyCausetWarning.md|PyCausetWarning]] | The base of every PyCauset warning, for filtering. |
| `PyCausetDTypeWarning` | A result dtype or a cast you should know about. |
| `PyCausetOverflowRiskWarning` | A cast that can lose values. |
| `PyCausetPerformanceWarning` | A slow or reduced path, such as a plot of a sample. |
| `PyCausetStorageWarning` | Files and memory: objects left behind, values dropped on load. |
| [[docs/classes/core/pycauset.StaleThunkError.md|StaleThunkError]] | A lazy block result whose inputs changed. |

## See also

- [[guides/index.md|Guides]]: the ideas and workflows behind these names
- [[docs/classes/index.md|Classes]] and [[docs/functions/index.md|Functions]]: the alphabetical lists
- [[guides/Linear Algebra Operations.md|Linear Algebra Operations]]: the engine's tour
- [[guides/Differences from NumPy.md|Differences from NumPy]]
- [[internals/DType System.md|DType System]]: how result dtypes are chosen
