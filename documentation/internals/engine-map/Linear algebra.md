# Linear algebra

Chapter of the [[internals/Architecture|engine map]]. Products (matrix-matrix, matrix-vector, block products for the eigensolvers), solvers and
factorizations (in RAM through LAPACK, past RAM through slabs), eigensolvers (dense LAPACK, top-k by
block Krylov-Schur or Spectra), matrix functions, norms, rank and determinants. Each entry is a
chain of rules (identity, bits, triangles, diagonals, lazy, dense) ending in a kernel of
`src/compute/cpu` or `src/compute/ooc`; most entries make a `core::Plan`, few read their pass sizes
back from it. This chapter draws each rule chain and rates every route against the shared layers.

## Charts and components

### Matmul rule chain

```mermaid
flowchart TD
  A["python matmul / @ (bind_matrix.cpp matmul_mm, Work::Cubic, BlasTurn)"] --> B["dispatch_matmul (LinearAlgebra.cpp:817)"]
  B --> G["grid operand: block::matmul"]
  B --> Z["zero block: pattern::zero_result"]
  B --> I["scaled identity rules, window_copy"]
  B --> MX["single/double mix: single_operand"]
  B --> NF["non-finite factors written out"]
  B --> VW["view rules: convert operand"]
  B --> CB["closure_block_product (MatVec.cpp:1260)"]
  B --> NM["nonfinite_matmul"]
  B --> RO["reordered_product"]
  B --> LZ["lazy_product: ProductRecipe, pending_result"]
  B --> MN["matmul_now then pack_as by resolve_product_structure"]
  MN --> PN["product_now (LinearAlgebra.cpp:1287)"]
  PN --> R5i["R5i int panels: Plan(panel_cost), reads working()"]
  PN --> BM["bounded_matmul, int_matmul_exact (no plan)"]
  PN --> R1["R1 identity"]
  PN --> R2["R2 bit: path count, bit kernels (no plan)"]
  PN --> R3["R3 triangular: cpu::matmul (no plan)"]
  PN --> R4["R4, R4b, R4c diagonal (no plan, raw writes)"]
  PN --> R5t["R5 thin A: Plan(panel_cost), cpu::product_panels"]
  PN --> R5["R5 dense: Plan(matmul_cost), tiled_work(plan)"]
  R5 --> GW["gemm_watched (CpuMatmul.cpp:66)"]
  GW --> T1["K small loops, dot, gemv, syrk"]
  GW --> PG["ooc::panel_gemm (StoredRows again)"]
  GW --> GG["gemm_grid row panels, 2e11 flops"]
  GW --> TG["ooc::tiled_gemm (PoolScratch, write_behind_account)"]
  GW --> SD["int split dgemm (storage scratch, raw writes)"]
  GW --> BL["blas ?gemm ILP64"]
```

### Matvec rule chain

```mermaid
flowchart TD
  V["matrix_vector_multiply (MatVec.cpp:979)"] --> VG["grid: block::matmul"]
  V --> VP["Plan(matvec_cost) never read back"]
  V --> VD["diagonal: binary_op"]
  V --> VS["uint64 with signed: dispatch_matmul"]
  V --> VB["bit_split_product, real_complex_product, single_precision_product"]
  V --> VL["lazy sum, lazy selection, pending A(Bx)"]
  V --> VM["measured_packed_product, dense_gemv_rule (ooc::dense_gemv)"]
  V --> VC["closure matvec: order::closure_product"]
  V --> VK["cpu::matrix_vector_multiply (CpuSolverMatvec.cpp:201)"]
  VK --> K1["16 MB row pieces, StoredRows again"]
  VK --> K2["packed_matvec (CpuMatvecPacked.cpp)"]
  VK --> K3["half_matvec 16 MiB or 256 KiB tiles"]
  V --> VF["fallback: dispatch_matmul(m, column)"]
  MB["matrix_block_multiply"] --> BP["ooc::block_product"]
  MB --> PC["per column matvec, nested plans"]
```

### Solve, inv, lu on slabs vs LAPACK

```mermaid
flowchart TD
  S["solve (Decompositions.cpp:644)"] --> SD["diagonal_solve"]
  S --> ST["triangular: packed solve or ?trsm, no plan"]
  S --> SS["slabbed: Plan(slab_lu_cost) reads claimed()"]
  S --> SR["RAM: Plan(solve_plan) then lu_factor nested"]
  SS --> SF["ooc::slab_lu_factor + slab_lu_back"]
  SR --> LF["lu_factor (own Plan, claimed() is 0 when nested)"]
  LF --> SF
  SF --> LR["Loader: std::async reads, read_soon_runs, read_done"]
  SF --> LL["cpu::lu_factor recursion, ?getrf leaves, ?trsm, ?gemm"]
  SR --> LS["cpu::lu_solve: trsm_right, raw x.data() writes"]
  INV["inv (derived_algebra::inverse)"] --> IT["upper triangular: triangular_inverse, no plan"]
  INV --> IB["Bunch-Kaufman: sytrf, sytri, no blocking"]
  INV --> IS["slabbed: solve_plan + lu_factor + slab_solve_with"]
  INV --> ID["dense: solve(a, eye), nested"]
  LU["lu (own Plan)"] --> LF
  LU --> UP["slab_lu_unpack"]
  CH["cholesky: Plan(slab_cholesky_cost)"] --> SC["ooc::slab_cholesky: ?herk, ?potrf L"]
  QR["qr, svd, lstsq, eigh, eig: lapack_input Plan(lapack_cost)"] --> LP["CpuLinalg.cpp LAPACK in std::vector, io::write_rows"]
```

### Eigen routes

```mermaid
flowchart TD
  E["eig, eigh, eigvals, eigvalsh (dense, cached_pair or derived vector)"] --> EL["lapack_input then cpu::eigh / cpu::eig"]
  K["eig_topk, eigvals_arnoldi, eig_skew, eigvals_skew"] --> W["eig_topk wrapper (Decompositions.cpp:1074): w, v made first"]
  W --> R["cpu::eig_topk (CpuIterative.cpp:246)"]
  R --> RD["dense_faster (n up to 8192): Plan(lapack_cost), convert float64"]
  RD --> RE["cpu::eigh / eig / skew_hermitian_solve (raw zheevd)"]
  R --> RS["streamed(): Plan::of, no governing plan"]
  RS --> RB["block_krylov_schur: build_for_passes then Plan(krylov_cost)"]
  RS --> RA["Spectra GenEigsSolver Arnoldi: no plan"]
  RB --> MV["MatVecOperator: matrix_block_multiply"]
  RA --> MV
```

### Components

| component | files | owns / decides | key entry points | who calls it | what it calls | deeper doc |
|---|---|---|---|---|---|---|
| product dispatch | `src/math/LinearAlgebra.cpp`, `include/pycauset/math/LinearAlgebra.hpp` | the matmul rule chain, product structure and dtype, lazy product recipes | `dispatch_matmul`, `matmul_now`, `product_now`, `dense_product_sum`, `nonnegative_int_power` | bindings, matvec fallback, matrix functions, pinv, block ops | promotion, pattern, block-ops, cpu kernels, lazy-recipes, core-plan | `documentation/internals/Compute Architecture.md` |
| product shared helpers | `src/math/LinearAlgebraShared.hpp` | `pending_result`, operand widening, non-finite scan | `pending_result`, `single_operand`, `int_plan` | 7 math units | object-factory, lazy-recipes | `documentation/internals/Architecture.md` §7 |
| matvec dispatch | `src/math/MatVec.cpp` | matvec and vecmat rule chain, block multiply width | `matrix_vector_multiply`, `vector_matrix_multiply`, `matrix_block_multiply`, `closure_block_product` | bindings, Krylov operators | cpu matvec kernels, ooc panels, order families | `documentation/internals/Compute Architecture.md` |
| vector products | `src/math/VectorProducts.cpp`, `src/compute/cpu/CpuSolver.cpp` | dot, vdot, cross, vector norm | `dot`, `cross_product`, `cpu::dot` | bindings, python `inner`, `vecdot` | value-reader, blas | `documentation/internals/Algorithms.md` |
| decompositions | `src/math/Decompositions.cpp` | solver and factorization rules, slab vs LAPACK route, derived caching | `solve`, `lstsq`, `inverse`, `lu`, `lu_factor`, `cholesky`, `qr`, `svd`, `eig*`, `pinv`, `matrix_norm`, `matrix_rank` | bindings | slab LU, CpuLinalg, derived-cache, core-plan | `documentation/internals/Algorithms.md` |
| determinant | `src/math/Determinant.cpp`, `include/pycauset/math/Determinant.hpp` | pivots by structure, det, slogdet | `determinant`, `slogdet` | bindings | lu_factor, derived-cache | `documentation/internals/Algorithms.md` |
| matrix functions | `src/math/MatrixFunctions.cpp`, `src/compute/cpu/CpuMatrixFunctions.cpp` | expm, sqrtm, logm routes by structure | `expm`, `sqrtm`, `logm` | bindings | map-family, eigh, gemm_watched, LAPACK Schur | `documentation/internals/Algorithms.md` |
| GEMM kernels | `src/compute/cpu/CpuMatmul.cpp` | which kernel runs a product, split dgemm for ints | `cpu::matmul`, `gemm_watched` | product dispatch | tiled GEMM, panels, blas, write-behind, long-run | `documentation/internals/Compute Architecture.md` |
| product panels | `src/compute/cpu/CpuProductPanels.cpp` | exact float panels for integer products | `int_product_panels`, `product_panels`, `panel_route` | R5i, R5 thin | stored-rows, buffer-pool, value-reader | this chapter |
| matvec kernels | `src/compute/cpu/CpuSolverMatvec.cpp`, `CpuMatvecPacked.cpp`, `CpuMatvecHalf.cpp`, `Popcount.*` | gemv over stored rows, packed, half, bits | `cpu::matrix_vector_multiply`, `packed_matvec`, `half_matvec`, `solve_triangular_packed` | matvec dispatch, triangular solve | stored-rows, order families | `documentation/internals/Compute Architecture.md` |
| LAPACK wrappers | `src/compute/cpu/CpuLinalg.cpp`, `Blas.hpp`, `BlasFunctions.def` | LAPACK cost, workspace, dense factor and solve | `lapack_cost`, `cpu::eigh`, `cpu::qr`, `cpu::lu_solve`, `trsm_right`, `triangular_inverse` | decompositions, matrix functions | blas, sink | `documentation/internals/Compute Architecture.md` |
| recursive LU | `src/compute/cpu/LuFactor.hpp` | recursive getrf2 with getrf leaves | `cpu::lu_factor` | slab LU, expm | blas, threads | none |
| BLAS guard and estimate | `src/compute/cpu/BlasGuard.cpp`, `BlasSpin.cpp`, `WorkEstimate.*` | BLAS turn, watched thread for long LAPACK steps | `BlasTurn`, `cpu::blocking` | bindings, kernels | thread-pool, long-run | `documentation/internals/Compute Architecture.md` |
| iterative eigen | `src/compute/cpu/CpuIterative.cpp`, `CpuBlockKrylov.cpp` | top-k route (dense, block Krylov-Schur, Arnoldi) | `cpu::eig_topk`, `block_krylov_schur`, `krylov_cost` | decompositions | matvec dispatch, Spectra, Eigen, core-plan | `documentation/internals/Algorithms.md` |
| ooc tiled GEMM | `src/compute/ooc/TiledGemm.hpp/.cpp` | tiles, grid, strips for out of core GEMM | `tiled_gemm`, `gemm_grid`, `tiled_strips`, `GemmOut` | gemm_watched | stored-rows, buffer-pool, write-behind | `documentation/internals/Out of Core.md` |
| ooc panels | `src/compute/ooc/Panels.hpp`, `PanelProduct.cpp` | 64 MB panels, thin products, gemv routes | `panel_gemm`, `dense_gemv`, `selection_gemv`, `rows_gemv`, `block_product` | gemm_watched, matvec | stored-rows, raw-rows | `documentation/internals/Out of Core.md` |
| ooc slab LU | `src/compute/ooc/SlabLu.hpp/.cpp` | slab sizes, groups, LU, Cholesky, solve by chunks | `slab_lu_factor`, `slab_cholesky`, `solve_by_chunks`, `slab_*_cost` | decompositions | read-route, write-behind, buffer-pool, LuFactor | `documentation/internals/Out of Core.md` |

## How it works

### Plans and how they are read back
- About 41 `core::Plan` constructions sit in the area (`src/math/LinearAlgebra.cpp` 6, `MatVec.cpp` 2, `Decompositions.cpp` 25, `MatrixFunctions.cpp` 4, `src/compute/cpu/CpuIterative.cpp` 3, `CpuBlockKrylov.cpp` 1). Only four sites read a plan back to size work: `src/math/Decompositions.cpp:207` and `:236` (`plan.claimed()` into `ooc::slab_cholesky` and `ooc::slab_lu_factor`), `src/math/LinearAlgebra.cpp:1163` (`panel_work`: `min(working(), work_want)` into `cpu::int_product_panels`) and `src/math/LinearAlgebra.cpp:1282-1285` (`tiled_work`: `claimed()` or else `work_want`, only when the route is `ooc.tiled_gemm`). Every other plan in the area is a check plus a reservation; the kernels size their own passes.
- Nested plans starve the slab LU. `lu` makes its own plan (`Decompositions.cpp:292`) and then calls `lu_factor`, which makes a second plan (`:244`). The inner plan is nested, so `claimed()` returns 0, `slab_factor` passes 0 (`:236`), and `ooc::slab_group` turns 0 into a group of one slab (`src/compute/ooc/SlabLu.cpp:76-83`). The same holds for `inv` past one slab (`Decompositions.cpp:827` then `lu_factor` at `:828`) and for the RAM `solve` (`:688` then `lu_factor`). `working()` would return the route's want under the caller's claim; the slab code reads `claimed()`.
- The `ooc.slab_lu` route's want is the work of `(slabs+1)/2` slabs, not every slab (`SlabLu.cpp:98`); its passes are fixed at 3.0 with no `passes_at` (`SlabLu.cpp:85-104`). `slab_solve_cost` declares its factor (operand 0) and X with their sweeps (F read once a group, X written a group's columns at a time); its two routes differ in want only, and the plan picks by bytes. `inv` past one slab is one composed plan (`Cost::parts`: `lu_factor`'s cost, then the solve's, sharing F). `ram.slab_lu` claims only the reader block and says `result_in_ram`.
- The matvec plan (`MatVec.cpp:987`, `vector_matrix_multiply` `:1376`) is never read back. Kernel pieces are fixed: 16 MB row pieces (`src/compute/cpu/CpuSolverMatvec.cpp:303`, `:360`), 64 MB panels (`src/compute/ooc/Panels.hpp` `kPanelBytes`), 16 MiB or 256 KiB tiles chosen by `is_file_backed` in `CpuMatvecHalf.cpp:205-206`.
- `matrix_block_multiply` (`MatVec.cpp:1235-1252`) falls back to one `matrix_vector_multiply` per column, each building its own matvec plan (nested), with a heap `DenseVector` and a `std::vector` column per call.

### Rules with no plan at all
- Products: R2 bit (`LinearAlgebra.cpp:1395-1430`), R3 triangular (`:1431-1450`), R4 diag@diag (`:1451-1504`), R4b diag@triangular (`:1505-1561`), R4c diag@any (`:1562-1593`, raw writes into `typed.data()` through `diag_dense_blocks` `:1031-1118`), `int_matmul_exact` (`:141-189`, a whole `std::vector` copy of `b`), `nonnegative_int_power` and `capped_product` (`:229-308`), `dot` (`src/math/VectorProducts.cpp:273-325`), `outer` (`src/math/Kron.cpp:185` through `kron`).
- Solvers: the triangular `solve` branch (`Decompositions.cpp:701-713`), the upper triangular `inv` (`:807-811`), `compute_k` (`src/compute/cpu/CpuSolver.cpp:48-148`, raw `LAPACKE_dtrtri` at `:85` with no `cpu::blocking`).
- Eigen: the Spectra Arnoldi route (`src/compute/cpu/CpuIterative.cpp:488-555`). The choice between Arnoldi and the block Krylov-Schur route is made by `core::Plan::of` residency with no governing plan (`CpuIterative.cpp:384-391`). The block route calls `build_for_passes` before its own `Plan(krylov_cost)` (`src/compute/cpu/CpuBlockKrylov.cpp:469-471`), so any operand build runs unplanned. `eig_topk` creates the output `w` and `v` before the solver's plan (`Decompositions.cpp:1128-1131`).
- `dense_product_sum` creates its result (`LinearAlgebra.cpp:1640`) before the per term plans (`:1644`), which then do not count the result.

### Writes and scratch
- In `src/compute/cpu/CpuLinalg.cpp`, `eigh_t`, `eig_t`, `qr_t`, `svd_dense`, `lstsq_dense` hand their results to the sink (`io::write_rows`), while `lu_solve_t` (`:598`), `cho_solve_t` (`:638`) and `solve_triangular_dense` (`:704-718`) copy B into X and run `?trsm` on `x.data()` directly. The dense solve family writes raw.
- `int_matmul_via_split_dgemm` (`src/compute/cpu/CpuMatmul.cpp:471-583`) keeps digit matrices and an int64 accumulator (`m x 2n`) as `DenseMatrix` storage with the comment "No RAM check: its buffers are storage" (`:494-495`) and writes the result raw (`:573-577`) with no write-behind accounting. The plan counts it through `int_split_storage_bytes` (`CpuMatmul.cpp:590`, used in `matmul_cost` `LinearAlgebra.cpp:1216-1278`).
- `triangular_gemm` (`CpuMatmul.cpp:680-748`) builds three `DenseMatrix` scratch blocks through the factory (up to 2 GiB) with no plan; `triangular_kernel` (`:771`) and `bit_x_dense_kernel` (`:856`) allocate a `std::vector<Acc>` per row.
- `cpu::packed_columns` in `CpuProductPanels.cpp:148-170` holds `n*w` in a `std::vector` and writes `c.data()` raw; the panels themselves go through `io::Stored` held rows and `core::PoolScratch`.
- `expm_typed` (`src/compute/cpu/CpuMatrixFunctions.cpp:274-419`) holds several `n^2` `std::vector` buffers and copies its result raw into `O.data()` (`:417`).
- `CpuBlockKrylov.cpp:178` allocates the basis as `DenseMatrix<double>(2*mcap, n)` and writes it through Eigen maps; each pass allocates fresh `std::vector` x and y (`:188-200`).
- `pinv` (`Decompositions.cpp:1459-1500`) scales `vs` and `uh` in serial raw loops before `dispatch_matmul`.

### Threads and BLAS
- `BlasTurn` (`src/compute/cpu/BlasGuard.cpp:48-64`, `kTurnFromWork` 2^24) is taken only for bindings declared `Work::Cubic` with a BLAS dtype (`src/bindings/bindings_common.hpp:209-246`). `_matrix_norm` (ord 2, -2, nuc run an SVD), `lu_solve`, `cho_solve`, `eig_topk`, `eigvals_arnoldi`, `eigvals_skew`, `eig_skew` are declared element sized (`src/bindings/bind_math.cpp:232-233`, `:300`, `:311`, `:409`, `:421`, `:432`, `:441`), so their dense LAPACK work runs without the turn.
- 32-bit narrowing at BLAS calls: `attempt_direct_path` casts M, N, K, lda, ldb, ldc to `int` (`CpuMatmul.cpp:295-300`); `trsm_right` and `solve_triangular_dense` pass `(int)nrhs`, `(int)n` (`CpuLinalg.cpp:543-576`, `:704-718`); `CpuSolverMatvec.cpp:187`, `:322`. `require_blas_dims` (`src/compute/cpu/CpuKernelsCommon.hpp:96-101`) guards the products, not every trsm path. The library is ILP64 (`Blas.hpp`), so the casts are the only narrowing.
- `triangular_inverse` and `symmetric_inverse` (`CpuLinalg.cpp` around `:782-850`) only call `begin_blocking_step`; `sytrf`/`sytri` run on the calling thread without `cpu::blocking`. `skew_hermitian_solve` calls `LAPACKE_zheevd` raw (`CpuIterative.cpp:586`).
- `cpu::blocking` (`WorkEstimate.hpp/.cpp`) moves a LAPACK step to a watched thread only when the estimate is 0.5 s or more at the 1024^3 flops per second dgemm rate.

### Solver routes
- An in RAM `solve` never calls `?getrf` directly: it goes through `ooc::slab_lu_factor` with one slab, whose leaf is the recursive `cpu::lu_factor` (`src/compute/cpu/LuFactor.hpp:155-161`, `?getrf` only at leaves of `m n min` up to 2e9), then `cpu::lu_solve` (`trsm_right`, blocks of 512, chunks of 1e11 flops).
- `cholesky` is `?potrf('L')` on column-major slabs with `?herk` updates (`SlabLu.cpp:587-690`, `:619`, `:678-679`), not `?potrf('U')` on A^T.
- `lu` unpacks the cached `lu_factor` slabs (`slab_lu_unpack`), it does not run its own LU on a copy.
- The dense `inv` builds an identity with `set_complex` and calls `solve(a, eye)` (`Decompositions.cpp:833` onward), a nested plan again.

### Products
- `gemm_grid` cuts row panels at 2e11 flops per panel (`src/compute/ooc/TiledGemm.cpp:65`), at least 512 rows, at most 64 panels, 2048 column blocks, plus a rule for a result over 1 GiB (a panel per 256 MiB) (`TiledGemm.hpp:124-138`). The matrix function `product()` uses a separate `panel_count` of 2e10 (`CpuMatrixFunctions.cpp:60-63`).
- The R5i integer route (`LinearAlgebra.cpp:1165-1196`) runs integer and bool operands as exact float32 or float64 panels (`cpu::int_product_panels`, `CpuProductPanels.cpp:217`, 16 MB least, 256 MB bands), then `bounded_matmul` (`:198-218`) widens copies that are not counted as temps.
- `matrix_power` (`python/pycauset/_internal/ops.py:579-631`) squares through `matmul` and falls back to `_nonnegative_int_power` on `OverflowError`; negative powers invert first.
- `cond` (`ops.py:199-227`) is two `_matrix_norm` calls (two SVDs for p = 2) or `norm(a,p)*norm(inv(a),p)`.
- `src/math/LinearAlgebraShared.hpp` is included by seven units: `Elementwise.cpp`, `ElementwiseMath.cpp`, `Conversions.cpp`, `Kron.cpp`, `VectorProducts.cpp`, `LinearAlgebra.cpp`, `MatVec.cpp`. It holds `pending_result` (`:92-111`), the one lazy result maker, plus `single_operand`, `uint64_with_signed`, `int_plan`, `nonfinite_entries`, `identity_scaled_operand`.

### Matrix functions
- `expm`, `sqrtm`, `logm` check for non-finite input with two full `unary_math` passes and `contains` before any work; `kernel_input` (`src/math/MatrixFunctions.cpp:129-133`) builds a plan without the operand list and always converts. `symmetric_fn` (`:99-124`) is `eigh` plus two `dispatch_matmul` with no plan of its own.

## Adoption

Legend: yes, part, no, n/a. Plan "yes" means a plan is built; sizes "yes" means the kernel takes its pass sizes from it.

| routine | dtype | class | family/kernel | reads | plan | sizes | writes | scratch | progress | lazy/derived |
|---|---|---|---|---|---|---|---|---|---|---|
| matmul R5 dense | yes | yes | yes (gemm_watched) | yes | yes | part: tiled_work only for ooc.tiled_gemm (`LinearAlgebra.cpp:1284`) | part: GemmOut accounted, split dgemm raw (`CpuMatmul.cpp:573`) | part: split dgemm storage unplanned check (`CpuMatmul.cpp:494`) | yes | yes (lazy_product) |
| matmul R5 thin | yes | yes | yes (product_panels) | yes | yes | no: work 0 means kLeastBytes (`CpuProductPanels.cpp:247`) | part: packed_columns raw (`:148-170`) | yes | yes | yes |
| matmul R5i int | yes | yes | yes (int_product_panels) | yes | yes | yes (`LinearAlgebra.cpp:1163`) | yes (io::Stored) | yes | yes | yes |
| matmul bounded / int exact | yes | yes | part | no: whole std::vector (`LinearAlgebra.cpp:141-189`) | no | no | no: raw | no | no | n/a |
| matmul R1 identity | yes | yes | yes | yes | n/a | n/a | yes | n/a | n/a | n/a |
| matmul R2 bit | yes | yes | yes (bit kernels) | yes | no (`:1395-1430`) | no | part: raw writable_row (`CpuMatmul.cpp:959-1041`) | part | part: throw_if_stopped per row | part: path count lazy |
| matmul R3 triangular | yes | yes | yes | part: convert first | no (`:1431-1450`) | no | part: raw | no: 2 GiB factory scratch (`CpuMatmul.cpp:680-748`) | no | n/a |
| matmul R4/R4b/R4c diagonal | yes | yes | part | yes | no (`:1451-1593`) | no | no: raw typed.data() (`:1081-1118`) | part | no | n/a |
| matrix_power | yes | yes | part | part | part: via matmul; int power none (`:259-308`) | no | no: raw in int power | no | no | n/a |
| matvec / vecmat | yes | yes | yes | yes | part: built, never read (`MatVec.cpp:987`) | no: fixed 16 MB / 64 MB | part: make_unique results | part: half new[] per tile (`CpuMatvecHalf.cpp:272`) | part | yes (pending A(Bx)) |
| block products | yes | yes | part | yes | part: nested per column (`MatVec.cpp:1235-1252`) | no | part | part | part | part |
| outer | yes | part | part (kron) | yes | no (`Kron.cpp:185`) | no | no: raw | n/a | no | no |
| dot / vdot / inner | yes | yes | part | part: whole read_rows vectors (`VectorProducts.cpp:273-325`) | no | no | n/a | no | no | no |
| cross | yes | part | no | yes | no | no | part | n/a | no | no |
| solve dense RAM | yes | yes | yes (slab LU 1 slab, trsm_right) | yes | part: nested lu_factor (`Decompositions.cpp:688`) | no: claimed() 0 (`:236`) | no: raw x.data() (`CpuLinalg.cpp:598`) | yes | part | n/a |
| solve slabbed | yes | yes | yes | yes (Loader) | yes | part: claimed() group; solve want equals min (`SlabLu.cpp:122-135`) | yes (write_rows accounted) | yes | yes | n/a |
| solve triangular | yes | yes | yes | part: ready_input | no (`Decompositions.cpp:701-713`) | no | no: raw (`CpuLinalg.cpp:704-718`) | n/a | no | n/a |
| lstsq | yes | yes | yes | yes | yes | no | yes (sink) | part: std::vector | yes (blocking) | n/a |
| inv | yes | yes | yes | yes | part: nested; triangular none (`Decompositions.cpp:807`) | no | part | part | part: BK no blocking | yes (derived) |
| pinv | yes | yes | part | yes | yes | no | no: raw serial loops (`:1459-1500`) | no | part | no |
| lu | yes | yes | yes | yes | part: outer then nested (`:292`, `:244`) | no: group 1 | yes | yes | yes | yes (cached_tuple) |
| lu_factor | yes | yes | yes | yes | yes | yes when top level (`:236`) | yes | yes | yes | yes |
| lu_solve / cho_solve | yes | yes | yes | yes | yes | no | no: raw (`CpuLinalg.cpp:598`, `:638`) | yes | no BlasTurn (`bind_math.cpp:300`, `:311`) | n/a |
| cholesky | yes | yes | yes (slab_cholesky) | yes | yes | yes (`Decompositions.cpp:207`) | yes | yes | yes | yes (cached) |
| qr | yes | yes | yes | yes | yes | no | yes (sink) | part: std::vector | yes | yes (cached_tuple) |
| svd / svdvals | yes | yes | yes | yes | yes | no | yes (sink) | part | yes | yes |
| det / slogdet | yes | yes | yes | yes | part: inside lu_factor_u | no | n/a | yes | yes | yes (derived scalar) |
| eig / eigh / eigvals / eigvalsh dense | yes | yes | yes | yes | yes | no | yes (sink) | part | yes | yes |
| top-k block Krylov-Schur | part: float64 | yes | yes | yes | part: build_for_passes before plan (`CpuBlockKrylov.cpp:470`) | no | part: Eigen maps raw | part: per pass vectors | yes | no |
| top-k Arnoldi (Spectra) | part | yes | part | yes | no (`CpuIterative.cpp:488-555`) | no | part | no | part: check per product | no |
| top-k dense / skew | part | yes | yes | yes | yes (`CpuIterative.cpp:401`) | no | part | part | no: zheevd raw, no BlasTurn | no |
| expm | yes | yes | yes | part: always converts (`MatrixFunctions.cpp:129`) | yes | no | no: raw O.data() (`CpuMatrixFunctions.cpp:417`) | no: n^2 vectors | yes | no |
| sqrtm / logm | yes | yes | yes | part | yes | no | no: raw | part | yes (trsyl3, trsm blocking) | no |
| norm (each ord) | yes | yes | yes: reduce family or SVD | yes | part: SVD ords only | no | n/a | n/a | part: no BlasTurn (`bind_math.cpp:232`) | yes (derived scalar) |
| cond | yes | yes | part (python) | yes | part | no | n/a | n/a | part | part |
| matrix_rank | yes | yes | yes (svd values) | yes | yes | no | n/a | n/a | yes | yes |
| trace | yes | yes | yes (reduce) | yes | n/a | n/a | n/a | n/a | yes | yes (pending products) |
| compute_k | part: float64 | part | part | part | no (`CpuSolver.cpp:48-148`) | no | no: raw | no: per column vectors | no: dtrtri unblocked | no |
| triangular inverse | yes | yes | yes | yes | no (`Decompositions.cpp:807-811`) | no | part | n/a | part: begin_blocking_step only | yes (derived) |

## Key call paths

- **`A @ B`** (dense float): `dispatch_matmul` (`LinearAlgebra.cpp`) -> `block::matmul` for grids ->
  rule chain (identity, bits, triangles, diagonals) -> `lazy_product` (pending, `ProductRecipe`) or
  `product_now` -> `core::Plan(matmul_cost)` -> `cpu::matmul` (`CpuMatmul.cpp`) -> `gemm_watched`
  -> BLAS per `gemm_grid` panel, `ooc::tiled_gemm` past RAM, or `ooc::panel_gemm` for thin products.
- **`A @ v`**: `matrix_vector_multiply` (`MatVec.cpp`) -> `Plan(matvec_cost)` -> `cpu::dense_gemv`
  (`panel_gemm`), `cpu::packed_gemv`, `half_matvec_rows`, or the order layer's `bit_matvec`.
- **`pc.solve(A, b)`**: `solve` (`Decompositions.cpp`) -> triangular branch (`?trsm`, no plan), or
  `lu_factor` (cached) -> `ooc::slab_lu_factor` (one slab in RAM: the recursive `cpu::lu_factor`
  leaf) -> `cpu::lu_solve`, or past RAM `solve_by_chunks`.
- **`pc.eigh(A)`**: `eigh` -> `derived_algebra` / `cached_pair` -> `lapack_cost` plan ->
  `eigh_t` (`CpuLinalg.cpp`) under `cpu::blocking` -> `io::write_rows`.
- **`pc.eigh(A, k=10)`**: `eig_topk` -> `Plan::of` residency picks block Krylov-Schur
  (`block_krylov_schur`, `krylov_cost`) or Spectra -> `matrix_block_multiply`.
- **`pc.expm(A)`**: `expm` (`MatrixFunctions.cpp`) -> non-finite check -> `kernel_input` ->
  `expm_typed` (`CpuMatrixFunctions.cpp`: Pade, scaling and squaring).

## Where to read more

- Product dispatch and kernels: `documentation/internals/Compute Architecture.md`.
- Algorithms (solvers, eigen, matrix functions): `documentation/internals/Algorithms.md`.
- Slabs, panels, tiles: `documentation/internals/Out of Core.md`.
- Plan semantics: `include/pycauset/core/MemoryPlan.hpp`, `documentation/dev/design/MEMORY_PLAN.md`.
- The raw readers and writers of the area: [[internals/engine-map/Memory and IO|Memory and I/O]].
