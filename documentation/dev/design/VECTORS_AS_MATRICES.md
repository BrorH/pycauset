# Vectors as ndim-1 matrices (design note, 2026-12-22)

Status: **approved by Bror (2026-12-22), in a re-sequenced order** (finding 2 of the engine-structure review):
the atlas compares shapes strictly (PR 389), `v.T` is `v` (PR 405, V2), `UnitVector` is deleted (V3), then the
orientation argument and one family at a time. The one-class step (§3 step 3-4) is the R3 handoff: it has no
clean halfway point and its product part belongs inside the product planner (P1).

## 1. The problem

A vector is a second object model beside the matrix one:

| | Matrix | Vector |
|---|---|---|
| C++ root | `MatrixBase` (structure classes, `ObjectFactory`, the operator layer) | `VectorBase` (`include/pycauset/vector/*`, 284 lines), `DenseVector<T>`, `UnitVector` |
| Storage | `rows x cols`, row-major | `n x 1` in `initialize_storage`, read as a row by every kernel |
| Bindings | `bind_matrix.cpp` | `bind_vector.cpp` (825 lines, 60 `.def`s: its own indexing, setitem, operators, compare, dot) |
| Structures | `Structure::DENSE`, `TRIANGULAR`, ... | `Structure::VECTOR`, `Structure::UNIT_VECTOR` (84 uses) |

Measured on r2 (5336bc7):

- `VectorBase` is named 557 times in `src` + `include`.
- **150 conversion sites** (`as_row_matrix` / `as_vector`): MatVec.cpp 49, VectorOps.cpp 15, VectorProducts.cpp 14,
  bind_vector.cpp 14, bind_math.cpp 11, Reductions.cpp 9, CpuSolverMatvec.cpp 6, and others. Each one wraps the vector as a
  `1 x n` `DenseMatrix` sharing its mapper, calls the matrix kernel, and unwraps the result. The kernels already
  treat a vector as a one-row matrix. Only the type system doesn't.
- **52 Python vector/matrix branches** (`isinstance(..., VectorBase)` and similar): ops.py 18, construct.py 12,
  shapes.py 8, reductions.py 4, arithmetic.py 4, and 6 more files.
- **The operand ladders.** `bind_matrix.cpp`'s arithmetic (`matrix_arith`, `matrix_power`) and `bind_vector.cpp`'s
  (`vector_arith`, `vector_power`, compare) each decide for themselves what the right-hand side is: a 0-d array, a
  scalar (`to_scalar_arg`), a NumPy array of some ndim, a vector, a matrix, a list. There are about eight such ladders
  and four scalar rules. They disagree: `M + [1, 2]` raises where `M // [1, 2]` works.

Both models break the project rules. There is one code path per operation and one definition of a class, but each
vector operation has two entries and a converter. A new operation has to be added twice. Its vector form can drift:
`v.T` is `(1, n)` here, while NumPy returns `v` itself.

## 2. The model

**A vector is a matrix with `ndim == 1`.** No second hierarchy.

- `PersistentObject` gets one field, `ndim_` (1 or 2, default 2). It is saved in the file header next to `rows`,
  `cols`, the structure and the view flags. Structure is still the class: `ndim` is a shape fact, like `rows`, not a
  structure, and it is not a flag store.
- A 1-d object is stored as **one row**: `rows == 1`, `cols == n`. That is what all 150 conversion sites build today,
  so every matrix kernel already reads it, with no conversion and no copy.
- `DenseVector<T>` becomes `DenseMatrix<T>` with `ndim_ = 1`. `VectorBase`, `DenseVectorBase`, `DenseVector<T>` and
  `Structure::VECTOR` are deleted.
- `UnitVector` (e_k, no storage): see decision V3.
- Python: `pc.DenseVector` and `pc.VectorBase` go. There is one `MatrixBase` type, and `x.ndim` says which kind it is.
  `pc.vector(...)`, `pc.asarray(1-d)`, `pc.zeros(n)` and the others return 1-d objects. A 1-d object prints and
  indexes as NumPy's 1-d arrays do.

### What the shape layer decides (once, in the operator layer)

NumPy's rules for 1-d operands go in the shared operator layer (operator-layer design, PR 30), once:

| Expression | NumPy | Rule in the layer |
|---|---|---|
| `M @ v` | `(m,)` | the product of `M` and `v` read as a column, a 1-d result |
| `v @ M` | `(n,)` | `v` as a row, a 1-d result |
| `v @ w` | scalar | `dot` |
| `v + M`, `M * v` | broadcast `v` over the rows | broadcast of a `(1, n)` row: the zip family's existing row broadcast |
| `v.T` | `v` | no-op (today `(1, n)`: a NumPy difference, deleted) |
| `v[i]`, `v[a:b]`, `v[mask]` | 1-d indexing | the matrix indexer on row 0 (`matrix_indexing.cpp`), the result's ndim from the key |
| `sum(v, axis=0)` | scalar | axis 0 of a 1-d object means axis 1 of its row |
| `outer`, `cross`, `kron` | as NumPy | unchanged entries, typed on `MatrixBase` |

The whole rule is one function, `shape_of(ndim, rows, cols)`, plus a `squeeze_to_1d` step on the way out. Both live in
the operator layer's result rule. No kernel learns about `ndim`.

### The operand front (the ladders)

One function, `operand_of(py::handle) -> Operand { scalar | engine object | refused }`, replaces the eight ladders.
It turns a 0-d array, a Python scalar or a NumPy scalar into a weak or strong scalar. It turns a list, a tuple or an
`ndarray` into an engine object, imported once by `numpy_import`, with its ndim kept. It returns `NotImplemented` for
anything else. Every binary operator and comparison, on matrices and on vectors, calls it once and then dispatches
through the operator layer. That ends `M + [1, 2]` raising while `M // [1, 2]` works, because both go through the
same front.

## 3. Migration plan (each step a PR; atlas identical, engine suite green in both lazy modes)

1. **`ndim_` on PersistentObject**, saved and loaded, with a format version bump (pre-alpha: old vector files are
   refused, not converted). Nothing reads it yet. Size S.
2. **The operand front** (`operand_of`), used by `matrix_arith` / `matrix_power` / compare on matrices. The ladders in
   `bind_matrix.cpp` go. Atlas: `M + [1, 2]` and friends become cells. Size M. This step stands on its own and is worth
   landing even if the rest waits.
   **Done** (catalog 644): `src/bindings/operand.hpp`, for the matrix operators (arithmetic, power, comparisons,
   bitwise, `@`) and the vector's arithmetic, power, comparisons and bitwise operators. Lists and tuples are operands
   there; comparisons and bitwise operators take a scalar through the engine's `scalar_operand` (`weak_scalar`'s
   NumPy calls are gone). Left for step 4: the vector's `@` and `dot` keep their own overloads (`v @ [1, 2]` still
   raises `TypeError`), and go with the vector entry points.
3. **Vectors become 1-row matrices in the engine.** `DenseVector<T>` is replaced by `DenseMatrix<T>` with `ndim 1`,
   and the 150 `as_row_matrix` / `as_vector` sites become identity code and are deleted. MatVec.cpp,
   VectorProducts.cpp and VectorOps.cpp lose their vector entry points, and `matrix_vector_multiply`, `vecmat` and
   `dot` become the product planner's cases (P1). Size L. The one risky step: it changes every product signature.
4. **`bind_vector.cpp` deleted.** Its indexing, setitem, operators, compare and dot are the matrix bindings' own, with
   the shape rule. Python's 52 branches go, and `VectorBase` is dropped from `__init__`, the stub and the docs. Size M.
5. **Docs**: Architecture.md, Bindings & Dispatch.md, Adding Operations.md ("a 1-d operand needs nothing"), the
   NumPy-differences page (`v.T`), the function pages via `tools/gen_api_docs.py`.

Expected net delta: about -2,000 to -3,000 lines (bind_vector.cpp 825, vector headers and sources 438, the conversion
sites, VectorOps.cpp's vector entries, the Python branches), against about +300 for the shape rule and the front.

## 4. Ordering against the sprint

- **P1 (the product planner) and step 3 rewrite the same functions** (matvec, vecmat, dot). Step 3 must land before
  P1, or P1 must absorb it. The sprint plan already makes slot 1's P1 wait for this migration.
- Step 2 touches only bindings (slot 5's files) and can run at any time.
- `out=` / `where=` (slot 3) should take their operands through `operand_of` once step 2 lands, not grow a ninth
  ladder.

## 5. Decisions for Bror

- **V1. Do it now or in R3.** Recommendation: land step 2 (the operand front) now, because it is small and fixes a
  real inconsistency. Start steps 3-4 only if the vector refactor checkpoint (Thursday 12:00) still leaves room.
  Otherwise steps 3-5 are the R3 handoff, in this note.
- **V2. `v.T` follows NumPy** (a no-op on 1-d). Recommendation: yes. A row vector is then `v.reshape(1, -1)` or
  `v[None, :]`, as in NumPy. Code that relied on `v.T @ w` for an outer product uses `outer`.
- **V3. `UnitVector`.** Decided 2026-12-22: deleted (no replacement function; a basis vector is
  `pc.zeros(n)` with one element set). If storage-free basis vectors matter later, they come back as a matrix
  structure class (a one-hot row), so they never need their own hierarchy again.
- **V4. Old vector files.** Decided 2026-12-22: no backwards compatibility at all (there is no user base). A
  transposed vector or a unit vector in an old file is refused.

## 6. Risks

- Step 3 touches every product and its tests at once. It needs the atlas, the read gate and TIMING within 5% before
  merge (slot 7 proves it), and it needs the merge gate to take it on a quiet day.
- Bit vectors: `DenseVector<bool>` pads to 64 bytes, as a bit-matrix row does (`as_row_matrix`'s check). The 1-row
  `DenseMatrix<bool>` must keep that padding, or the first step copies.
- Python users who check `isinstance(x, pc.VectorBase)` break (pre-alpha: fine, documented in the change log).
