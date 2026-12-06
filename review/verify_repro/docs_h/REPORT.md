# Tester H: what the documentation promises (snap5)

All runs: `PYTHONPATH=/tmp/claude-0/s/420303154837/scratchpad/snap5 python ...`, `pc.set_num_threads(2)` unless stated.
Scripts: c/t_*.py, final_repro*.py (minimal repros of the findings below), extract.py/runpage.py (doc blocks), cmtcheck.py (commented outputs).
Counts: docs 12, wrong error / silent behaviour 6 (one of them a bundle of minor items), known-finding routes 3 (one-liners at the end).

---------------------------------------------------------------------------------------------------
## Page: docs/functions add / subtract / multiply (and Differences from NumPy)

## 1. Bool + bool gives int8 and bool * bool stays bool; the pages say int32
- kind: docs
- quote: "Bool operands count in int32 (NumPy keeps bool)"
```python
import numpy as np, pycauset as pc; pc.set_num_threads(2)
b = pc.matrix(np.array([[True, False], [True, True]]))
print(pc.add(b, b).dtype, pc.subtract(b, b).dtype, pc.multiply(b, b).dtype)
```
- PyCauset: int8 int8 bool (the warning says "an integer dtype"). The Differences page says int8 and that bool*bool stays bool. NumPy: bool, TypeError (subtract), bool.
- seed none; n 2; threads 2.

## Page: Differences from NumPy ("A causal set from a matrix")

## 2. pc.causet(matrix=3*C) is refused, but the page says it is accepted and gives relation_fraction 3.0
- kind: docs
- quote: "a matrix of another dtype is not refused yet ... relation_fraction() of 3 * C is 3.0"
```python
import numpy as np, pycauset as pc; pc.set_num_threads(2)
C = pc.causal_matrix(np.triu(np.ones((4, 4), bool), 1))
pc.causet(matrix=3 * C)   # TypeError: matrix must be of dtype bool (the relation), not int8
```
- A float64 dense matrix is refused the same way. The refusal is the better behaviour, so the page is what is out of date.
- seed none; n 4; threads 2.

## Page: Matrix Guide (block matrices note; print example)

## 3. Block-matrix note: svd is listed as working and comparisons as absent; svd raises and comparisons work
- kind: docs
- quote: "Block matrices work for ... svd and save / load"; "comparisons ... are absent"
```python
import numpy as np, pycauset as pc; pc.set_num_threads(2)
rng = np.random.default_rng(0)
BM = pc.matrix([[pc.matrix(rng.random((2, 2))), pc.matrix(rng.random((2, 2)))]])
pc.svd(BM)                       # TypeError: this operation does not take a BlockMatrix
print(type(BM == BM).__name__, type(BM < 3).__name__)   # BlockMatrix BlockMatrix
```
- The Differences page lists svd as raising, so this page contradicts it.
- seed 0; 2x4; threads 2.

## 7. Matrix Guide print example shows a dtype and a short form that print does not produce
- kind: docs
- quote: `print(matrix)  # <TriangularMatrix shape=(50, 50) dtype=bool>`
```python
import pycauset as pc; print(pc.causal_matrix(50, seed=1))
```
- PyCauset: `TriangularMatrix(shape=(50, 50), seed=1)` followed by the values, with no dtype. (In the guide's own block the size is 100.)
- seed 1; n 50; threads 2.

## Page: docs/functions cross

## 4. cross of two bool vectors raises TypeError; the page says ValueError
- kind: docs
- quote: "ValueError: ... two bool vectors"
```python
import pycauset as pc
pc.cross(pc.vector([True, False, True]), pc.vector([False, True, True]))  # TypeError
```
- NumPy also raises TypeError (np.cross on bool calls subtract), so the code agrees with NumPy and the page is wrong.
- seed none; n 3.

## Page: docs/functions compute_k

## 5. compute_k accepts a window view; the page says ValueError
- kind: docs
- quote: "ValueError: ... a window"
```python
import numpy as np, pycauset as pc; pc.set_num_threads(2)
C = pc.causal_matrix(30, seed=3)
K = pc.compute_k(C[1:5, 1:5], 2.0)     # accepted: TriangularMatrix
c = np.asarray(C[1:5, 1:5]).astype(float)
print(np.allclose(np.asarray(K), c @ np.linalg.inv(2 * np.eye(4) + c)))  # True
```
- The result is correct. Either the page or the check is out of date.
- seed 3; n 30 (window 4); threads 2.

## Page: docs/functions materialize, Lazy Evaluation guide

## 6. materialize(T.T) of a triangular or causal matrix returns a lazy transposed view
- kind: docs
- quote: materialize returns "a view written out" (stored); Lazy guide: `assert not E.is_lazy`
```python
import pycauset as pc; pc.set_num_threads(2)
C = pc.causal_matrix(30, seed=3)
print(pc.materialize(C.T).is_lazy)   # True
```
- The same happens for float TriangularMatrix(n, has_diagonal=True).T. Values are right.
- seed 3; n 30; threads 2.

## Page: docs/functions last_io_trace

## 8. norm is not traced; the page says norms are
- kind: docs
- quote: "Traced calls ... the decompositions and norms"
```python
import numpy as np, pycauset as pc; pc.set_num_threads(2)
pc.norm(pc.matrix(np.random.default_rng(0).random((4, 4))))
print(pc.last_io_trace())     # None
```
- sum and max record nothing either. cond, matrix_rank and svdvals do record a trace.
- seed 0; n 4; threads 2.

## Page: set_memory_reserve / Storage and Memory guide

## 9. The default memory reserve is 8.5% of RAM, not 10%
- kind: docs
- quote: "10% of RAM, at most 2 GiB"
```python
import pycauset as pc; print(pc.set_memory_reserve(None))   # 1433846579
```
- On this machine RAM is 16868786176 bytes, so 1433846579 is exactly 8.5%. 10% would be 1686878617, which is also under 2 GiB.

## Page: set_backing_dir

## 10. set_backing_dir creates the directory at once
- kind: docs
- quote: "created when the first file-backed object needs it"
```python
import os, pycauset as pc
d = "/tmp/claude-0/s/420303154837/scratchpad/testH/bd_new"
pc.set_backing_dir(d); print(os.path.isdir(d))   # True: no file-backed object exists yet
```

## Page: classes/TriangularMatrix (structure table), Lazy Evaluation guide

## 11. The class rules for U with Identity fail for float16 and complex_float16; the pages disagree about the class of U + U.T
- kind: docs (wrong result class; the values are right)
- quote: the table says U ± Identity is "TriangularMatrix (with diagonal)" and U * Identity is "DiagonalMatrix"; it also says U + U.T is "SymmetricMatrix"
```python
import pycauset as pc, warnings; warnings.simplefilter("ignore"); pc.set_num_threads(2)
for dt in ["float16", "complex_float16", "float64", "uint8", "uint64"]:
    U = pc.TriangularMatrix(3, dt, has_diagonal=True)
    for i in range(3):
        for j in range(i, 3): U[i, j] = 1 + i + j
    I = pc.identity(3, dtype=dt)
    print(dt, *(type(x).__name__ for x in (U + I, U - I, I - U, U * I, I * U, U + U.T)))
```
- float16 and complex_float16 give Dense, Dense, Dense, Triangular, Triangular, Dense. float32, float64 and int8 follow the table. uint64 gives Dense for U - I and I - U. U + U.T is Dense for uint8, uint64 and float16. The Lazy page lists those as dense, so the two pages disagree.
- seed none; n 3; threads 2.

## Page: docs/functions I

## 12. The documented keyword form pycauset.I(n) does not work
- kind: docs
- quote: signature `pycauset.I(n)`
```python
import pycauset as pc; pc.I(n=3)   # TypeError: __init__(): incompatible constructor arguments
```
- pc.I(3) works. The keyword `n` is not accepted, and the error is a raw pybind message.

---------------------------------------------------------------------------------------------------
## Page: classes AntiSymmetricMatrix (from_triangular)

## 13. AntiSymmetricMatrix.from_triangular silently drops a nonzero diagonal
- kind: silent (wrong error)
```python
import numpy as np, pycauset as pc; pc.set_num_threads(2)
T = pc.TriangularMatrix(2, "float64", has_diagonal=True); T[0, 0] = 5.0; T[0, 1] = 2.0; T[1, 1] = -3.0
print(np.asarray(pc.AntiSymmetricMatrix.from_triangular(T)).tolist())   # [[0,2],[-2,0]]: 5 and -3 are gone
pc.antisymmetric(np.array([[5.0, 2.0], [-2.0, -3.0]]))                  # ValueError
```
- Hermitian.from_triangular and SkewHermitian.from_triangular raise ValueError for a bad diagonal. Expected: ValueError here too.
- seed none; n 2; threads 2.

## Page: synthetic.transitive_percolation

## 14. transitive_percolation accepts float, bool and bytes seeds
- kind: wrong error (silent)
```python
import pycauset as pc
print(pc.synthetic.transitive_percolation(0.3, 10, seed=1.0).seed)   # 1164115433906158532
print(pc.synthetic.transitive_percolation(0.3, 10, seed=True).seed)  # True
pc.synthetic.transitive_percolation(0.3, 10, seed=2.5); pc.synthetic.transitive_percolation(0.3, 10, seed=b"ab")  # accepted
```
- The page says seed works as in pc.causet (int, str or None). pc.causet raises TypeError for float and bool seeds.

## Page: causet

## 15. pc.causet(n=True) is accepted as n = 1
- kind: wrong error (silent)
```python
import pycauset as pc; print(pc.causet(n=True))   # <CausalSet n=1 ...>
```
- The page says TypeError for an n of another type. seed=True does raise.

## Page: save

## 16. pc.save into a missing directory creates the directory
- kind: silent (undocumented)
```python
import numpy as np, pycauset as pc, os
d = "/tmp/claude-0/s/420303154837/scratchpad/testH/missing_dir_x/sub"
pc.save(pc.matrix(np.ones((2, 2))), d + "/x.pycauset"); print(os.path.exists(d + "/x.pycauset"))   # True
```
- NumPy's np.save raises FileNotFoundError. The save page does not mention that directories are created.

## Several pages (route of known finding 7: pybind internals in messages)

## 17. Raw pybind or C++ messages instead of the documented TypeError or ValueError
- kind: wrong error (new routes)
- pc.solve(vector, b), pc.solve([], b), pc.lstsq(vector, b)
- pc.eigvals_skew / pc.eig_skew with k=None, k='x', k=1.5 or k=2**70; pc.eigvals_arnoldi with k=2**70
- pc.zeros / ones / empty / identity / causal_matrix with a size of 2**70
- Each gives "incompatible function arguments" or an overflow message instead of a clean TypeError or ValueError. The arguments are listed in sigfuzz.txt.

## 18. Minor signature edges
- kind: wrong error / silent (minor)
- pc.set_export_max_bytes(True) is accepted as a 1-byte ceiling, while pc.set_num_threads(True) raises TypeError.
- eig_skew, eigvals_skew and eigvals_arnoldi accept k=True.
- pc.compute_k(C, float('nan')) returns a matrix of nan with no error.
- plot_hasse(max_points=-1) fails with "Sample larger than population or is negative" (from random.sample); max_points=2.5 fails with an internal TypeError.
- np.sum(M, axis=1, where=True) is accepted, although the page does not list `where`.

---------------------------------------------------------------------------------------------------
## New routes of known findings (one line each)
- 117: the lazy product `(A@A)@v` and `pc.sum(A@A)` differ in the last bits between 1, 2 and 4 threads (n=129: maxdiff 5.7e-14; n=1000: 1.6e-12; seed 31).
- 120/121: slogdet(2.5 * SkewHermitian complex_float16, n=2) is off by about 2e-3.
- 57: dot of int* with uint64 raises ValueError.
- Note: float dense A@B is lazy only from 65,536 elements (n=256). The Lazy guide's table is unclear about this; the matmul page states it.

---------------------------------------------------------------------------------------------------
## Covered with no finding
- Every python block in docs/guides and docs/docs (132 pages, 348 blocks). 260 blocks were executed; the rest are signature blocks. No real example fails. The values in output comments match (cmtcheck.py).
- Every documented signature matches inspect.signature (sigs.py).
- Constructors and their errors. Linear-algebra sweep: 15 dtypes x 7 classes x views (.T/.H/.conj/scalar multiple/slice) x n 0, 1, 2, 17, 65 (seeds 20, 21), compared with NumPy. LA edges: structure kept by inv, solve_triangular, LinAlgError cases, qr modes, lu/svd shapes, cond of rectangular matrices, rank, norm edges.
- Structured element-wise class rules. matmul structure table and the dtype of C@C by n. Bitwise ops against NumPy for every integer pair. matrix_power. compute_k. eigvals_skew / eig_skew / arnoldi for n 1 to 300.
- sum / mean / any / all for every dtype, class and view, n 0 to 65.
- Derived cache: 10 write routes x 13 functions x 4 views; relations derived from views; save/load.
- IO round trips for every class, dtype and view; npy/npz/convert_file/to_numpy; the export guard. Settings. debug_mode. MemoryHint / AccessPattern. StaleThunkError.
- causet / CausalSet / MinkowskiDiamond: order against coordinates for d = 2, 3, 4; volume; links; past/future/interval; chains/layers; MM; validate; save/load/checksum. synthetic generators.
- vis: caps, warnings, force, Hasse segments = links (93/93), the 4-D warning. Figures were written to files only. Pauli-Jordan page. Lazy table for n 1 to 200.
- Threads (1, 2, 4): dot, sums, norms, matvecs (structured and causal), C@C, arnoldi are deterministic. The GIL is released.
- Speed at N = 1024 and 2048 is within about 1.5x of NumPy (no speed finding).
- Random op sweep: 4 seeds, about 2400 cases, n 0 to 129, no failures.
- The "not have" table on the Differences page: each item raises as stated.

## Housekeeping
- The test for finding 16 was first run as `pc.save(M, "/nonexistent_dir/x.pycauset")`, which created /nonexistent_dir/x.pycauset outside the scratchpad. Removing it was blocked by the safety check, so it is still there; please delete it.
