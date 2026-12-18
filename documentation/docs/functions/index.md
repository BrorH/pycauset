# Functions

Every function page, A to Z. The [[docs/index.md|API Reference]] groups the same names by topic.

| function | summary |
| :-- | :-- |
| [[docs/functions/pycauset.add.md|add]] | The element-wise sum `a + b` with NumPy's broadcasting (the `+` operator's function form). |
| [[docs/functions/pycauset.antisymmetric.md|antisymmetric]] | An `AntiSymmetricMatrix` (A = -A.T; the strict upper triangle stored) in the input's dtype. |
| [[docs/functions/pycauset.argwhere.md|argwhere]] | The indices of the non-zero elements as rows of a matrix (NumPy's `argwhere`). |
| [[docs/functions/pycauset.array.md|array]] | A vector from 1-D data or a matrix from 2-D data (NumPy's `np.array`). |
| [[docs/functions/pycauset.asarray.md|asarray]] | A PyCauset vector (1-D input) or matrix (2-D input), as NumPy's `asarray`. |
| [[docs/functions/pycauset.bitwise_and.md|bitwise_and]] | Element-wise AND: `a & b`. |
| [[docs/functions/pycauset.bitwise_nand.md|bitwise_nand]] | Element-wise NAND: `~(a & b)` (no NumPy equivalent). |
| [[docs/functions/pycauset.bitwise_nor.md|bitwise_nor]] | Element-wise NOR: `~(a \| b)` (no NumPy equivalent). |
| [[docs/functions/pycauset.bitwise_not.md|bitwise_not]] | Element-wise NOT (NumPy's `invert`, the `~` operator): logical for bool, two's complement for integers. |
| [[docs/functions/pycauset.bitwise_or.md|bitwise_or]] | Element-wise OR: `a \| b`. |
| [[docs/functions/pycauset.bitwise_xnor.md|bitwise_xnor]] | Element-wise XNOR: `~(a ^ b)` (no NumPy equivalent). |
| [[docs/functions/pycauset.bitwise_xor.md|bitwise_xor]] | Element-wise XOR: `a ^ b`. |
| [[docs/functions/pycauset.bool.md|bool]] | The `"bool"` dtype token (bit-packed storage). |
| [[docs/functions/pycauset.causal_matrix.md|causal_matrix]] | A causal matrix: a strictly upper triangular `TriangularMatrix` of dtype bool (bit-packed). |
| [[docs/functions/pycauset.causet.md|causet]] | A causal set: sprinkled into a spacetime region, or built from a causal matrix. |
| [[docs/functions/pycauset.cholesky.md|cholesky]] | The Cholesky factor L, `L @ L.H = a`, of a symmetric / Hermitian positive-definite matrix. |
| [[docs/functions/pycauset.clear_io_traces.md|clear_io_traces]] | Forget the recorded IO traces (a diagnostic helper; nothing depends on them). |
| [[docs/functions/pycauset.compute_k.md|compute_k]] | K = C (aI + C)^-1 for a causal matrix C and a scalar a, without forming the inverse. |
| [[docs/functions/pycauset.cond.md|cond]] | The condition number (NumPy's `linalg.cond`). |
| [[docs/functions/pycauset.convert_file.md|convert_file]] | Convert a file between the `.pycauset`, `.npy` and `.npz` formats. |
| [[docs/functions/pycauset.cross.md|cross]] | The cross product of two vectors of length 3. |
| [[docs/functions/pycauset.det.md|det]] | The determinant of a square matrix (NumPy's `linalg.det`; `det` and `determinant` are two names for it). |
| [[docs/functions/pycauset.determinant.md|determinant]] | The determinant of a square matrix (NumPy's `linalg.det`; `det` and `determinant` are two names for it). |
| [[docs/functions/pycauset.diag.md|diag]] | NumPy's `diag`: a diagonal matrix from a 1-D input, or a 2-D input's diagonal. |
| [[docs/functions/pycauset.diagonal.md|diagonal]] | NumPy's `diagonal`: the elements `a[i, i + offset]` as a new vector of `a`'s dtype. |
| [[docs/functions/pycauset.divide.md|divide]] | The element-wise quotient `a / b` with NumPy's broadcasting (the `/` operator's function form). |
| [[docs/functions/pycauset.dot.md|dot]] | NumPy's `dot`: the inner product of two vectors, otherwise the matrix product. |
| [[docs/functions/pycauset.eig.md|eig]] | The eigenvalues and right eigenvectors of a general square matrix (NumPy's `linalg.eig`). |
| [[docs/functions/pycauset.eig_skew.md|eig_skew]] | The `k` eigenpairs of largest magnitude of a real skew-symmetric matrix. |
| [[docs/functions/pycauset.eigh.md|eigh]] | The eigenvalues and eigenvectors of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigh`). |
| [[docs/functions/pycauset.eigvals.md|eigvals]] | The eigenvalues of a general square matrix (NumPy's `linalg.eigvals`). |
| [[docs/functions/pycauset.eigvals_arnoldi.md|eigvals_arnoldi]] | The `k` eigenvalues of largest magnitude by a restarted Krylov method. |
| [[docs/functions/pycauset.eigvals_skew.md|eigvals_skew]] | The `k` eigenvalues of largest magnitude of a real skew-symmetric matrix. |
| [[docs/functions/pycauset.eigvalsh.md|eigvalsh]] | The eigenvalues of a real symmetric or complex Hermitian matrix (NumPy's `linalg.eigvalsh`). |
| [[docs/functions/pycauset.empty.md|empty]] | A new vector (`shape` an int) or dense matrix (`shape` a pair), its elements not set. |
| [[docs/functions/pycauset.flatnonzero.md|flatnonzero]] | The flat indices of the non-zero elements (NumPy's `flatnonzero`): `i * cols + j`. |
| [[docs/functions/pycauset.get_bool_print.md|get_bool_print]] | The current print setting of bool objects (`set_bool_print`). |
| [[docs/functions/pycauset.get_memory_pool.md|get_memory_pool]] | The memory pool's limit and the bytes of freed storage it holds now. |
| [[docs/functions/pycauset.get_memory_reserve.md|get_memory_reserve]] | The memory reserve: bytes of RAM PyCauset leaves free for the rest of the machine. |
| [[docs/functions/pycauset.get_memory_threshold.md|get_memory_threshold]] | The memory threshold: objects up to this many bytes live in RAM, larger ones in files. |
| [[docs/functions/pycauset.get_num_threads.md|get_num_threads]] | The number of threads of the thread pool. |
| [[docs/functions/pycauset.hermitian.md|hermitian]] | A `HermitianMatrix` (A = A.conj().T; the upper triangle stored) of a complex dtype. |
| [[docs/functions/pycauset.I.md|I]] | The `IdentityMatrix` class under a short name. |
| [[docs/functions/pycauset.identity.md|identity]] | An identity matrix (`IdentityMatrix`: no stored elements), square or rectangular. |
| [[docs/functions/pycauset.info.md|info]] | What a `.pycauset` file holds and where it comes from (writer, date, platform, `attrs`), without loading it. |
| [[docs/functions/pycauset.inv.md|inv]] | The inverse of a square matrix (NumPy's `linalg.inv`). `invert` is element-wise NOT. |
| [[docs/functions/pycauset.invert.md|invert]] | Element-wise NOT (NumPy's `invert`, the `~` operator): logical for bool, two's complement for integers. |
| [[docs/functions/pycauset.last_io_trace.md|last_io_trace]] | The record of the most recent traced call, or of the most recent call of one operation. |
| [[docs/functions/pycauset.load.md|load]] | Open a `.pycauset` file: the matrix, vector, block matrix or causal set saved in it. |
| [[docs/functions/pycauset.load_npy.md|load_npy]] | Import a NumPy `.npy` file as a matrix (2-D) or vector (1-D). |
| [[docs/functions/pycauset.load_npz.md|load_npz]] | Import one array of a NumPy `.npz` archive as a matrix (2-D) or vector (1-D). |
| [[docs/functions/pycauset.lstsq.md|lstsq]] | The least-squares solution x minimizing `\|\|a @ x - b\|\|` (NumPy's `lstsq(a, b)[0]`). |
| [[docs/functions/pycauset.lu.md|lu]] | The LU decomposition with partial pivoting, `a = P L U` (SciPy's `linalg.lu`; NumPy has none). |
| [[docs/functions/pycauset.materialize.md|materialize]] | `a` with its elements stored: a lazy result is computed, a view written out; values never change. |
| [[docs/functions/pycauset.matmul.md|matmul]] | The matrix product `a @ b` (NumPy's `matmul`), the engine choosing the kernel by structure and dtype. |
| [[docs/functions/pycauset.matrix.md|matrix]] | A matrix from 2-D data, or a block matrix from a grid of matrices. |
| [[docs/functions/pycauset.matrix_power.md|matrix_power]] | The integer power `a^n` of a square matrix (NumPy's `linalg.matrix_power`), by repeated squaring. |
| [[docs/functions/pycauset.matrix_rank.md|matrix_rank]] | The numerical rank: the number of singular values above `tol` (NumPy's `linalg.matrix_rank`). |
| [[docs/functions/pycauset.max.md|max]] | NumPy's `max`: the largest element of a matrix or vector. Also the method `A.max()`. |
| [[docs/functions/pycauset.min.md|min]] | NumPy's `min`: the smallest element of a matrix or vector. Also the method `A.min()`. |
| [[docs/functions/pycauset.multiply.md|multiply]] | The element-wise product `a * b` with NumPy's broadcasting (the `*` operator's function form). |
| [[docs/functions/pycauset.nonzero.md|nonzero]] | The indices of the non-zero elements (NumPy's `nonzero`). Also the method `A.nonzero()`. |
| [[docs/functions/pycauset.norm.md|norm]] | The norm of a vector or matrix with NumPy's `ord` values, computed in the engine. |
| [[docs/functions/pycauset.ones.md|ones]] | A new vector (`shape` an int) or dense matrix (`shape` a pair) filled with ones. |
| [[docs/functions/pycauset.outer.md|outer]] | The outer product of two vectors: `out[i, j] = a[i] * b[j]`, a dense matrix. |
| [[docs/functions/pycauset.pauli_jordan.md|pauli_jordan]] | The Pauli-Jordan matrix iΔ = i (K_R - K_A) of a causal set (Pauli-Jordan guide). |
| [[docs/functions/pycauset.pinv.md|pinv]] | The Moore-Penrose pseudoinverse (NumPy's `linalg.pinv(a, rtol=None)`). |
| [[docs/functions/pycauset.plot.md|plot]] | Plot a causal set: its Hasse diagram (the same as `plot_hasse`). |
| [[docs/functions/pycauset.plot_causal_matrix.md|plot_causal_matrix]] | Plot a causal set's causal matrix as a heatmap (Plotly). |
| [[docs/functions/pycauset.plot_embedding.md|plot_embedding]] | Plot a causal set's elements at their spacetime coordinates (Plotly). |
| [[docs/functions/pycauset.plot_hasse.md|plot_hasse]] | Plot a causal set's Hasse diagram: its elements at their coordinates, lines between links. |
| [[docs/functions/pycauset.qr.md|qr]] | The QR decomposition `a = Q R` (NumPy's `linalg.qr`). |
| [[docs/functions/pycauset.rank.md|rank]] | The numerical rank: the number of singular values above `tol` (NumPy's `linalg.matrix_rank`). |
| [[docs/functions/pycauset.save.md|save]] | Save a matrix, vector, block matrix or causal set to a `.pycauset` file. |
| [[docs/functions/pycauset.save_npy.md|save_npy]] | Write a matrix or vector to a NumPy `.npy` file, through the size-guarded export. |
| [[docs/functions/pycauset.save_npz.md|save_npz]] | Write a matrix or vector to a NumPy `.npz` archive, through the size-guarded export. |
| [[docs/functions/pycauset.set_backing_dir.md|set_backing_dir]] | Set the directory of the files behind large matrices and vectors. |
| [[docs/functions/pycauset.set_bool_print.md|set_bool_print]] | How bool matrices and vectors print: 1 / 0, or a grid of block characters. |
| [[docs/functions/pycauset.set_export_max_bytes.md|set_export_max_bytes]] | Set the largest NumPy export, in bytes. |
| [[docs/functions/pycauset.set_io_trace.md|set_io_trace]] | Turn the IO trace (`last_io_trace`) on or off; it is off by default. |
| [[docs/functions/pycauset.set_memory_pool.md|set_memory_pool]] | Set how many bytes of freed result storage PyCauset keeps for reuse (the memory pool). |
| [[docs/functions/pycauset.set_memory_reserve.md|set_memory_reserve]] | Set the memory reserve: RAM that PyCauset leaves free for the rest of the machine. |
| [[docs/functions/pycauset.set_memory_threshold.md|set_memory_threshold]] | Set the memory threshold: new objects up to `limit` bytes live in RAM, larger ones in files. |
| [[docs/functions/pycauset.set_num_threads.md|set_num_threads]] | Set the number of threads of PyCauset's thread pool and of OpenBLAS (one budget). |
| [[docs/functions/pycauset.set_progress.md|set_progress]] | Show the progress bar of long calls: one line on stderr, rewritten in place. |
| [[docs/functions/pycauset.show.md|show]] | Plot a causal set and open it in the browser: its embedding (`causet.plot_embedding().show()`) for a sprinkled set, its Hasse diagram in layers (`pc.plot(causet).show()`) for a set without coordinates (one built from a causal matrix). |
| [[docs/functions/pycauset.slogdet.md|slogdet]] | The sign and log of the absolute determinant (NumPy's `linalg.slogdet`), from the LU pivots. |
| [[docs/functions/pycauset.solve.md|solve]] | The solution X of `a @ X = b` (NumPy's `linalg.solve`). |
| [[docs/functions/pycauset.solve_triangular.md|solve_triangular]] | The solution X of `a @ X = b` for a triangular, diagonal or identity `a`: one triangular solve. |
| [[docs/functions/pycauset.subtract.md|subtract]] | The element-wise difference `a - b` with NumPy's broadcasting (the `-` operator's function form). |
| [[docs/functions/pycauset.sum.md|sum]] | The sum of all elements, or of each row or column (NumPy's `sum`). Also the method `x.sum(axis)`. |
| [[docs/functions/pycauset.svd.md|svd]] | The singular value decomposition `a = U @ diag(S) @ Vh` (NumPy's `linalg.svd`): `?gesdd`. |
| [[docs/functions/pycauset.svdvals.md|svdvals]] | The singular values of a matrix, descending (the S of `svd`, without U and Vh). |
| [[docs/functions/pycauset.symmetric.md|symmetric]] | A `SymmetricMatrix` (A = A.T; the upper triangle stored, half the memory) in the input's dtype. |
| [[docs/functions/pycauset.synthetic.md|synthetic]] | Synthetic orders: chains, antichains, percolation, grids, explicit posets. |
| [[docs/functions/pycauset.to_numpy.md|to_numpy]] | A new NumPy array with the values of a matrix, vector or block matrix. |
| [[docs/functions/pycauset.trace.md|trace]] | The sum of the diagonal of a matrix (NumPy's `trace`). |
| [[docs/functions/pycauset.vecdot.md|vecdot]] | The conjugate dot product `sum(conj(a) * b)` (NumPy's `vecdot` of two vectors). |
| [[docs/functions/pycauset.vector.md|vector]] | A vector from 1-D data (NumPy's 1-D `np.array`). |
| [[docs/functions/pycauset.where.md|where]] | NumPy's `where`. With one argument, `where(condition)` is `nonzero(condition)`. |
| [[docs/functions/pycauset.zeros.md|zeros]] | A new vector (`shape` an int) or dense matrix (`shape` a pair) filled with zeros. |
