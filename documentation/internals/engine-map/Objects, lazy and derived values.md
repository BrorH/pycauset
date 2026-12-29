# Objects, lazy and derived values

Chapter of the [[internals/Architecture|engine map]]. How a matrix holds, defers and remembers its values. The object model: one class per
structure for every dtype (`DenseMatrix`, `TriangularMatrix`, the four packed symmetry kinds,
`DiagonalMatrix`, `IdentityMatrix`, `DenseVector`, `BlockMatrix`), each a `PersistentObject` with
view state (factor, conjugation, transposition, window), copy on write behind one write gate, and
views over a causal matrix's bits. Evaluation: pending storage with five recipe kinds, realized on
the first read or read by consumers that never realize it; the derived-value cache keyed on the
exact view; block matrices lowered onto their leaves; destinations for `out=` and in-place results.

## Charts and components

### Objects and evaluation: how a matrix holds, defers and remembers its values

Every matrix and vector is a `PersistentObject`: a shared `MemoryMapper` (its bytes, its version and
its derived-value cache) plus view state (factor, conjugation, transposition, window). The class is
the structure. A result is either stored, a view of another's storage, a view over a causal matrix's
bits, or pending: the eager class over storage that a recipe will fill on its first read.

```mermaid
flowchart TB
    subgraph CAT["Catalogue and dispatch"]
        types["Types.hpp: Structure, DataType"]
        traits["MatrixTraits: C++ type to DataType"]
        disp["DTypeDispatch: offered, ClassOf, make_matrix, open_matrix, adopt_matrix, visit_matrix"]
        fac["ObjectFactory: create_matrix, identity_matrix, storage_bytes, clone_matrix"]
        cq["ClassQuestions: cls::as, expect, bit_view, typed_window, stored_diagonal"]
    end
    subgraph OBJ["Objects"]
        po["PersistentObject: mapper, factor, conj, transposed, view_origin, write policy, write gate"]
        mb["MatrixBase: logical shape, window offsets, clone helpers, element access"]
        cls["classes: Dense, DenseBits, Triangular, Causal (bit triangle), Symmetric family, Diagonal, Identity"]
        bv["bit views: BitClosure, BitScaledMatrix over C bits"]
        grid["BlockMatrix: partitions and leaves, 0-byte storage"]
        vec["VectorBase, DenseVector"]
    end
    subgraph MAP["Storage"]
        mm["MemoryMapper: RAM or mapped file, version, cache slots"]
        pend["pending storage: producer, recipe, ensure, realize, produce, fulfil"]
    end
    subgraph EVAL["Evaluation"]
        rec["LazyRecipe kinds: Product, Elementwise (Add Sub Mul Abs Cast), Selection, Relation, WriteOut"]
        pr["pending_result: planned class, eager producer, class check"]
        makers["makers: lazy_product, lazy_zip, lazy_abs, lazy_cast, lazy_selection, deferred_write_out, relation_matrix"]
        cons["recipe readers: matvec, reordered_product, sum, trace, diagonal, window, element, made rows, bounds, plan, save"]
        sw["lazy_enabled switch"]
        dc["DerivedCache: cached, cached_vector, cached_matrix, cached_tuple, cached_pair"]
        da["DerivedAlgebra: scalar, vector, inverse records"]
        slots["value-range slots: extremes, magnitudes"]
        dpers["derived export and import (save, load)"]
    end
    subgraph DEST["Destinations"]
        dest["Destination: take, Aside, assign"]
    end
    subgraph BLK["Grids"]
        bops["BlockOps: grid_of, cut, tilewise, matmul, mirrored_tiles"]
    end
    vr["ViewValue: factor and conjugation rule"]
    types --> disp
    traits --> disp
    disp --> cls
    disp --> bv
    fac --> disp
    cq --> cls
    po --> mm
    mb --> po
    cls --> mb
    bv --> cls
    grid --> mb
    vec --> po
    cls --> vr
    bv --> vr
    mm --> pend
    pend --> rec
    makers --> pr
    pr --> pend
    pr --> disp
    sw --> makers
    cons --> rec
    dc --> mm
    da --> dc
    slots --> mm
    dpers --> dc
    po -- "write gate bumps version" --> mm
    dest --> po
    bops --> grid
    grid --> bops
```

The life of a pending result (a product; the other kinds differ only in the recipe and the eager call):

```mermaid
sequenceDiagram
    participant U as user
    participant E as dispatch_matmul
    participant L as lazy_product
    participant P as pending_result
    participant M as MemoryMapper (pending)
    participant C as consumer (matvec, sum, trace)
    participant R as any other reader
    participant K as matmul_now (eager)
    U->>E: P = A @ B
    E->>L: after closure, nonfinite, reorder rules
    L->>L: plan_lazy_product: lazy on, size, dtypes, depth at most 8
    L->>P: ProductRecipe (clones of A and B)
    P->>M: MemoryMapper::pending(producer, recipe)
    P-->>U: eager class and dtype over pending storage
    U->>C: P @ v, sum(P), trace(P), P[i, j]
    C->>M: recipe() (no ensure)
    C-->>U: A (B v), (1 L)(R 1), sum(A * B.T), a block of the grid
    U->>R: any element touch, export, write, copy
    R->>M: get_data(), ensure()
    M->>M: before_realize, runner (GIL released), call_once
    M->>K: producer under Plan Outside and Destination Aside
    K-->>M: eager storage, checked against the planned class
    M->>M: adopt, keep its derived values, drop the recipe, version kept
    M-->>R: the stored bytes
```

The derived-value cache:

```mermaid
flowchart LR
    q["whole-matrix call: det, sum, eigvals, lu_factor, links, ..."] --> key["view_key: quantity, params, dtype, structure, diagonal, factor, conj, transposed, cell key"]
    key --> look{"mapper cache_get at this version"}
    look -- "hit" --> ans["answer (clone for objects)"]
    look -- "miss" --> alg{"DerivedAlgebra: a record of another view of this storage"}
    alg -- "relation r, factors in range" --> der["derived answer, kept under the view's key"]
    alg -- "none" --> comp["compute"]
    comp --> keep{"keepable: objects in RAM, at most 64 MiB"}
    keep -- "yes" --> put["cache_put at the version read before computing, and a record"]
    w["write gate: ensure_unique, assign, sink whole write"] --> bump["bump_version: entries dropped"]
    put --> sv["save: scalar entries in metadata, objects as sections"]
    sv --> ld["load: same engine build only, CacheCheck on first use"]
    ld --> look
```

The class hierarchy (every class is all its marker bases; class questions go by tag):

```mermaid
classDiagram
    PersistentObject <|-- MatrixBase
    PersistentObject <|-- VectorBase
    MatrixBase <|-- DenseMatrixBase
    MatrixBase <|-- DiagonalMatrixBase
    MatrixBase <|-- IdentityMatrixBase
    MatrixBase <|-- TriangularMatrixBase
    MatrixBase <|-- BlockMatrix
    DenseMatrixBase <|-- DenseMatrix_T
    DenseMatrixBase <|-- DenseMatrix_bool
    DiagonalMatrixBase <|-- DiagonalMatrix_T
    IdentityMatrixBase <|-- IdentityMatrix_T
    TriangularMatrixBase <|-- TriangularMatrix_T
    TriangularMatrixBase <|-- TriangularMatrix_bool
    TriangularMatrixBase <|-- BitScaledMatrix_T
    TriangularMatrixBase <|-- SymmetricMatrixBase
    SymmetricMatrixBase <|-- AntiSymmetricMatrixBase
    AntiSymmetricMatrixBase <|-- HermitianMatrixBase
    HermitianMatrixBase <|-- SkewHermitianMatrixBase
    SkewHermitianMatrixBase <|-- SymmetricMatrix_T
    AntiSymmetricMatrixBase <|-- BitClosureMatrix
    BitClosureMatrix <|-- BitClosure_T
    BitView <|-- BitClosureMatrix
    BitView <|-- BitScaledMatrix_T
    VectorBase <|-- DenseVectorBase
    DenseVectorBase <|-- DenseVector_T
    DenseVectorBase <|-- DenseVector_bool
    class PersistentObject {
        mapper (shared, copy on write)
        scalar, conjugated, transposed
        view_origin, write policy
        ensure_unique()
    }
    class MatrixBase {
        logical rows, cols, offsets
        view_clone, scaled_clone, transposed_clone, windowed_clone
        element_as_double, element_as_complex
    }
    class BitView {
        is_materialized()
        materialized_copy()
        cell_key(), cells(), bits()
    }
    class BlockMatrix {
        row_parts, col_parts, leaves
        resolved(), window(), writable_leaf()
    }
```

### Components

| Component | Files | What it owns or decides | Key entry points | Who calls it | What it calls | Deeper doc |
|---|---|---|---|---|---|---|
| Enums | `core/Types.hpp` | `Structure` (codes 0 to 11, 8 unused), `DataType` (14 dtypes, code 7 removed), the dtype name table, kind predicates, the storage tier | `dtype_name`, `is_*_dtype`, `is_storage_tier` | everything | none | [[internals/DType System|DType System]] |
| Type traits | `core/MatrixTraits.hpp` | C++ element type to `DataType` | `MatrixTraits<T>::data_type` | classes, dispatch | none | Adding Types |
| Catalogue and dispatch | `core/DTypeDispatch.hpp` | which (structure, dtype) pairs exist (`offered`), which class holds each (`ClassOf`), tag to class without RTTI | `offered`, `is_offered`, `make_matrix`, `open_matrix`, `adopt_matrix`, `visit_matrix`, `visit_dtype`, `visit_dtype_in`, `with_blas_data` | factory, bindings, persistence, entries | `cls::expect` | Adding Types |
| Object factory | `core/ObjectFactory.hpp/.cpp` | new storage, zero blocks, a class's storage size for a plan | `create_matrix`, `identity_matrix`, `one_element`, `storage_bytes`, `clone_matrix`, `create_vector` | entries, kernels, `MatrixBase::clone`, `EntryPlan` | `make_matrix`, `adopt_matrix` | Adding Types |
| Class questions | `core/ClassQuestions.hpp` | which class an object is, by tag | `cls::as`, `expect`, `bit_view`, `closure`, `typed_window`, `stored_diagonal`, `holds_structure` | entries, families, kernels | none | OPERATOR_LAYER.md |
| Persistent object | `core/PersistentObject.hpp/.cpp` | the storage handle, view state, write gate (copy on write, fork, loaded files, version bump), placement of new storage, write policy | `ensure_unique`, `ensure_unique_whole`, `initialize_storage`, `adopt_storage`, `set_scalar` | every class, `Destination` | `MemoryMapper`, `core::Plan::place`, `ParallelCopy` | [[internals/Memory and Data|Memory and Data]] |
| Matrix base | `matrix/MatrixBase.hpp`, `src/matrix/MatrixBase.cpp` | logical shape, window offsets, the clone helpers, element access | `view_clone`, `scaled_clone`, `transposed_clone`, `windowed_clone`, `get_element_as_*`, `as_bit_view` | everything | `ObjectFactory::clone_matrix`, `compose_factors` | Architecture.md |
| Storage classes | `DenseMatrix.hpp`, `DenseBitMatrix.hpp/.cpp`, `TriangularMatrix.hpp/.cpp`, `TriangularBitMatrix.hpp/.cpp`, `SymmetricMatrix.hpp`, `DiagonalMatrix.hpp`, `IdentityMatrix.hpp` | one class per structure for every dtype; each a layout, `get`/`set` (the stored value), `element_as_*` (the view rule) | `get`, `set`, `fill`, `data`, `transpose`, `multiply_scalar`, `storage_bytes` | dispatch, readers, kernels | `view_value`, the write gate | Adding Types |
| Bit views | `matrix/BitClosureMatrix.hpp` | `C +- C.T` and `k * C` (with a diagonal shift) read from C's bits; materialized on the first write | `BitClosure<T>`, `BitScaledMatrix<T>`, `bit_unit`, `cells`, `cell_key`, `materialized_copy` | element-wise, scalar ops, map family, value bounds, eigensolvers, matvec, value reader | `ParallelFor`, `access::layout_of`, `view_value` | `LAZY.md` L2 |
| Vectors | `vector/VectorBase.hpp`, `src/vector/VectorBase.cpp`, `vector/DenseVector.hpp`, `src/vector/DenseVector.cpp` | 1-D storage: factor and conjugation, no orientation, no window | `DenseVector<T>`, `get`, `set`, `data` | everything | the write gate, `view_value` | Memory and Data |
| Grid class | `matrix/BlockMatrix.hpp`, `src/matrix/BlockMatrix.cpp` | a grid of leaves (clones), its dtype, its view state pushed into the leaves | `BlockMatrix`, `of_leaves`, `resolved`, `window`, `element`, `writable_leaf`, `set_leaf`, `take_grid`, `promote_dtypes` | `pc.block`, `pc.matrix`, `BlockOps`, `Destination::assign` | `block::cut`, `block::tilewise`, `convert` | [[internals/Block Matrices|Block Matrices]] |
| Grid operations | `math/BlockOps.hpp`, `src/math/BlockOps.cpp`, `src/bindings/bind_block.cpp` | lowering element-wise ops and products onto leaves; refinement; cuts | `grid_of`, `cut`, `tilewise`, `matmul`, `mirrored_tiles`, `refine_partitions` | about 20 entries | each entry's own call per tile, `dispatch_matmul`, `dense_product_sum`, `add` | `BLOCK_MATRICES.md` §6, §8 |
| View rule | `math/ViewValue.hpp` | value = conj?(raw * factor), structural zeros +0, Hermitian diagonal, factor composition | `view_value`, `view_values`, `view_changes_zero`, `hermitian_diagonal`, `compose_factors` | every class's `element_as_*`, value reader, view readers | none | `OPERATOR_LAYER.md` §3.1 |
| Pending storage | `core/MemoryMapper.hpp/.cpp` (pending part), `core/LazyRecipe.hpp` | storage filled on the first access, once; the recipe readers read first | `pending`, `is_pending`, `recipe`, `ensure`, `produce`, `fulfil`, `count_recipe_read`, `set_runner` | `pending_result`, `relation_matrix`, every accessor | the producer, `Plan::Outside`, `Destination::Aside` | `LAZY.md` L3 |
| Lazy makers | `src/math/LinearAlgebraShared.hpp` (`pending_result`, `keep_operand`, `recipe_depth`), `LinearAlgebra.cpp`, `Elementwise.cpp`, `ElementwiseMath.cpp`, `Conversions.cpp`, `src/order/RelationMatrix.cpp` | when a result is deferred, its class, the recipe | `lazy_product`, `plan_lazy_product`, `lazy_zip`, `lazy_abs`, `lazy_cast`, `lazy_selection`, `deferred_write_out`, `relation_matrix` | `dispatch_matmul`, `add`/`subtract`/`elementwise_multiply`, `unary_math`, `convert`, indexing, save, order bindings | the eager entries as producers | `LAZY.md` |
| Recipe readers | `LinearAlgebra.cpp` (`pending_product_view`, `pending_sum_view`, `pending_selection_view`, windows, elements, diagonal, `reordered_product`), `Elementwise.cpp` (`elementwise_rows`, `view_rows`, `make_rows`, `made_rows`), `MatVec.cpp`, `Reductions.cpp`, `ReductionsAxis.cpp`, `ReduceFamily.hpp`, `ValueBounds.cpp`, `EntryPlan.cpp` | answers from a recipe without computing the storage | see "New or corrected facts" | matvec, matmul, reductions, indexing, the plan, the packed and panel kernels | the operands' own routes | `LAZY.md` L3, L5 |
| Lazy switch | `src/core/ProcessState.cpp`, `core/ScalarUtils.hpp` | whether lazy forms are made | `lazy_enabled()`, `_set_lazy` | the makers, bit-view and factor-view creators | none | Lazy Evaluation guide |
| Derived cache | `math/DerivedCache.hpp`, `src/core/ProcessState.cpp` (counters) | whole-matrix results kept on the storage under the exact view; keep rules | `cached`, `cached_when`, `cached_vector`, `cached_matrix`, `cached_tuple`, `cached_pair`, `view_key` | decompositions, reductions, determinant, causal-matrix questions | `MemoryMapper::cache_get` / `cache_put` | `DERIVED_CACHE.md` |
| Derived algebra | `math/DerivedAlgebra.hpp` | one view's answer from another view's record | `derived_algebra::scalar`, `vector`, `inverse`, `basis_of`, `factors_in_range` | sum, trace, det, slogdet, norm, rank, svdvals, eigvals, eigvalsh, inv | the cache, `stored_magnitudes` | `DERIVED_CACHE.md` (L4) |
| Value-range slots | `src/math/Reductions.cpp` (`extremes_slot`, `kept_extremes`, `record_extremes`, `stored_magnitudes`, `remember_magnitudes`), `ZipFamily.hpp` (`Bounds`) | an integer object's exact range, a float object's stored magnitudes | `extremes`, `int_range`, `measures_extremes`, `stored_magnitudes` | value bounds, matvec, the algebra | the mapper cache | `VALUE_BOUNDS.md` |
| Derived persistence | `src/bindings/bind_persistence.cpp` (`_derived_cache_export*`, `_derived_cache_import*`, `_CacheCheck`), `python/pycauset/_internal/persistence.py` | which entries go with a file, when they are trusted | the four bindings | `pc.save`, `pc.load` | `cache_snapshot`, `cache_put` with checks | Container Format |
| Destination | `core/Destination.hpp/.cpp`, `python/pycauset/_internal/api/inplace.py` | `A += x` and `out=`: the result written into the destination's own storage, or the destination takes the result's state | `Destination`, `Destination::take`, `Aside`, `open`, `assign` | zip, map, scan, matmul's dense result, grid sums, save sections, Python `into` | `view_clone`, `adopt_storage`, `bump_version` | `MEMORY_PLAN.md` §3.6 |

## How it works

### Lazy (pending) results

- **There are five recipe kinds.** `LazyRecipe` (`core/LazyRecipe.hpp:13-20`) has five
  subclasses: `ProductRecipe` (`math/LinearAlgebra.hpp:29`), `ElementwiseRecipe` with
  `Op { Add, Sub, Mul, Abs, Cast }` (`LinearAlgebra.hpp:46-50`), `SelectionRecipe`
  (`LinearAlgebra.hpp:124-127`), `order::RelationRecipe` (`order/RelationMatrix.hpp:32-38`, the only
  one overriding `before_realize`: the build notice) and `WriteOutRecipe` (`src/math/Conversions.cpp:180-183`,
  anonymous namespace).
- **Two ways to make pending storage.** `pending_result` (`src/math/LinearAlgebraShared.hpp:92-111`:
  a weak pointer to the recipe in the producer, the eager result checked against the planned class,
  dtype, shape and stored diagonal, a factor or conjugation written out) has six callers:
  `lazy_product` (`LinearAlgebra.cpp:353`), `lazy_selection` (`:641`), `lazy_zip` (`Elementwise.cpp:573`),
  `lazy_abs` (`ElementwiseMath.cpp:446`), `lazy_cast` (`Conversions.cpp:130`), `deferred_write_out`
  (`Conversions.cpp:189`). The relation matrix calls `MemoryMapper::pending` directly
  (`src/order/RelationMatrix.cpp:86`), with no class check (its producer is `order::materialise`).
- **Who creates each kind**:
  - `lazy_product`: from `dispatch_matmul` (`LinearAlgebra.cpp:1027`), after `closure_block_product`,
    `nonfinite_matmul` and `reordered_product`.
  - `lazy_zip`: from `add`, `subtract`, `elementwise_multiply` (`Elementwise.cpp:805-815`), not from
    `elementwise_entry` (so a grid's per-leaf sums, `tilewise` over `elementwise_entry`, are never lazy).
    Integer pairs are lazy too (bool with an integer, the dtype from value bounds, not uint64:
    `Elementwise.cpp:551-563`).
  - `lazy_abs` (`ElementwiseMath.cpp:429-450`, from `unary_math` `:478`): float32 / float64.
  - `lazy_cast` (`Conversions.cpp:116-133`, from `convert` with `Keep::Structure`, `:147`).
  - `lazy_selection` (`LinearAlgebra.cpp:625-656`): stepped slices of dense float / complex storage and
    unit-step square windows of packed float storage, from `matrix_indexing.cpp:378` and `:1328`.
  - `deferred_write_out` (`Conversions.cpp:185-190`): a window being saved, from `_materialize_for_save`
    (`src/bindings/bind_matrix.cpp:917`), computed by `_save_pending` straight into the payload section.
  - `order::relation_matrix` (`RelationMatrix.cpp:74-89`): the causal matrix of points or edges, from
    `bind_order.cpp:156`, `:220`, the links (`CausalMatrix.cpp:49`), the interval layers
    (`CausalMatrix.cpp:63`) and `moved_matrix` (`RelationMatrix.cpp:204`).
- **What the switch `lazy_enabled()` covers.** Defined in
  `src/core/ProcessState.cpp:14`, set by `_set_lazy` (`bind_core.cpp:299`). It turns off: lazy products
  (`LinearAlgebra.cpp:326`), sums (`Elementwise.cpp:528`), abs (`ElementwiseMath.cpp:432`), casts
  (`Conversions.cpp:119`), the closures `C +- C.T` (`Elementwise.cpp:48`), closures of two cast views
  (`:114`), the diagonal shifts `C +- cI` (`:135`), integer factor views (`ScalarOps.cpp:222`, except an
  identity) and two-valued views `k * C` (`ScalarOps.cpp:285`, `:596`). It does **not** turn off
  `lazy_selection`, `deferred_write_out` or the relation matrices: with `PYCAUSET_LAZY=0` those stay
  pending.
- **An open destination declines only the element-wise kinds.** `lazy_zip`, `lazy_abs`, `lazy_cast` test
  `core::Destination::open()`; `plan_lazy_product` (`LinearAlgebra.cpp:325-342`) and `lazy_selection`
  do not. A pending product handed to a destination is realized when the destination takes it:
  `core::assign` -> `take_state` -> `adopt_storage` reads `get_data_size()`, which calls `ensure()`
  (`Destination.cpp:128-142`, `PersistentObject.cpp:191-196`).
- **Depth and size rules differ per kind.** Depth at most 8 is enforced by `lazy_product`
  (`LinearAlgebra.cpp:346-347`), `lazy_zip` (`Elementwise.cpp:542-543`), `lazy_abs` (`ElementwiseMath.cpp:441-442`),
  `lazy_cast` (`Conversions.cpp:123-124`). `deferred_write_out` counts depth but never caps it
  (`Conversions.cpp:188`). Selections and relations have depth 1 (`lazy_selection` refuses a pending source,
  `LinearAlgebra.cpp:634`). The size floor (min side 16, at least 2^16 elements) holds for products,
  sums, abs, casts and selections; none for relation matrices and write-outs.
- **Realization, step by step** (`src/core/MemoryMapper.cpp:344-441`). Every storage accessor calls
  `ensure()` (`get_data`, `get_data_size`, `get_offset`, `get_filename`, `is_private`, `is_heap`,
  `is_temporary`, `read_handle`, `written_since_mapped`: `MemoryMapper.hpp:79-147`, `.cpp:328-341`).
  `realize()` runs the recipe's `before_realize` on the calling thread, then the runner (the bindings set
  one that releases the GIL), then `realize_now` under `std::call_once` and a `Destination::Aside`,
  `run_producer` under `core::Plan::Outside` (the lazy result is the user's storage, not the reading
  call's), and `take_produced`: adopt the storage, copy the producer's derived-cache snapshot into the
  pending mapper (a sum's extremes measured while writing: `:411-413`), drop the recipe and with it the
  operands. The version does not move. A producer that throws leaves the storage pending.
- **`produce()` and `fulfil()` are a second path, for save.** `_save_pending` (`bind_persistence.cpp:409-442`)
  opens a section of the staging file under `SectionStorage`, makes the save's plan
  (`entry_plan("save", ...)`), declines when the plan places the payload in RAM, then calls
  `produce()` under a fresh `Destination(section)`: `produce` does not set `Destination::Aside`, and
  whichever routine makes the result, its new storage is the section
  (`PersistentObject::initialize_storage` asks `Destination::take_new_storage`). The
  mapper is then `fulfil`led by `_take_saved` with the saved file mapped copy-on-write (`:445-457`).
- **Consumers that read a recipe instead of realizing it**:
  - matrix-vector products (`matrix_vector_multiply`, `MatVec.cpp:976-1100`, and `vector_matrix_multiply`
    `:1396`): `rows_product` (stored rows made by `make_rows`, `:924-950`), `lazy_sum_product`
    (`A x +- B x`, `:875-891`), `lazy_selection_product` (`cpu::selection_gemv`, `:953-961`), the pending
    product `A (B x)` (`:1019-1035`), the packed kernel's made rows (`CpuMatvecPacked.cpp:467`, `:539`), the
    dense panel product's made rows (`ooc/PanelProduct.cpp:150-152`, `:324`).
  - matrix products: `reordered_product` (chain order by multiply-adds, `LinearAlgebra.cpp:361-404`), the
    relation route of `closure_block_product`.
  - `sum`: `product_sum` (`(1^T L)(R 1)`, `Reductions.cpp:109-140`); `reduce::run` reads a pending
    element-wise result's made rows (`ReduceFamily.hpp:491-494`, `run_rows` `:354-371`); axis sums:
    `distributed_sums` over pending sums (`ReductionsAxis.cpp:77-82`, `:176-189`), the product route for a
    pending product or relation (`:190-192`).
  - `trace`: `trace_compute` (`Reductions.cpp:289-300`, `sum_of_product_blocks`).
  - `diagonal`: `pending_product_diagonal` (`VectorOps.cpp:152`, `LinearAlgebra.cpp:574-623`).
  - windows and elements: `pending_product_window` / `pending_product_element` (`matrix_indexing.cpp:1229`,
    `:1258`, `:1317`, `:1341`); the element route counts its reads per storage (`count_recipe_read`, limit
    64 for integers, a quarter of the grid's blocks for floats: `LinearAlgebra.cpp:559-571`), then the
    product is computed.
  - value bounds: `pending_int_bound` (an integer product's range from its operands' ranges,
    `ValueBounds.cpp:64-76`).
  - the plan: `entry_plan`'s `storages_of` declares a pending element-wise result's operands, not the
    result (`EntryPlan.cpp:22-33`); a pending product declares nothing. `core::Plan` takes a pending
    storage as resident (`MemoryPlan.cpp:83`, `:292-295`).
  - structure checks: a pending cast is asked through its operand (`StructureChecks.cpp:273-276`).
  - the order layer: `TriangularMatrix<bool>::get` answers a pending relation by the pair test
    (`TriangularBitMatrix.cpp:152-153`); `relation_of`, `build_planned`, `build_for_passes`,
    `build_for_rows_on_demand` (`RelationMatrix.cpp:93-270`).
  - introspection: `is_lazy`, `_pending` (`bind_matrix.cpp:631-662`) never realize.
  - decliners (they see a pending storage and take another route, none realizes it on purpose):
    `io::StoredRows` (`StoredRows.cpp:51`), gathers (`Gather.cpp:188`, `:2265`), `dense_product_sum`
    (`LinearAlgebra.cpp:1634`), the dense matmul preparation (`:1223`), Krylov (`CpuIterative.cpp:386`),
    matvec's stored-block rule (`MatVec.cpp:714`, `:1230`).
  - explicit realizers: `materialize` and pickling's `storage_buffer`, grids leaf by leaf
    (`bind_matrix.cpp:805`, `:937-941`).
- **Recipes are told apart by RTTI** in five places: `pending_recipe<R>` (`LinearAlgebra.cpp:417`),
  `pending_selection_view` (`:663`), `elementwise_rows` (`Elementwise.cpp:656`), `pending_relation` and
  `build_planned` (`RelationMatrix.cpp:95`, `:244`). `LazyRecipe` has no kind tag.

### Views over a causal matrix's bits

- **The bit-view kinds.** `BitClosure<T>` holds int8, int16, int32, float64 **and
  complex128** cells (`BitClosureMatrix.hpp:149-156`: `k * (C - C.T)` with a complex k, the Pauli-Jordan
  operator). `BitScaledMatrix<T>` has a third value, the diagonal shift (`C + cI`, `I - C`, `C - 2I`:
  `bit_shift`, `Elementwise.cpp:144-175`). Closures also come from two cast views (`2C - 2C.T`:
  `try_view_closure`, `Elementwise.cpp:113-125`), from widening (`ValueBounds.cpp:182-188`), from the map
  family's two-valued rule (`MapFamily.hpp:611`, `:619`, used by `scalar_op`), from the eigensolvers'
  real form (`Decompositions.cpp:923`) and from a file (`bind_matrix.cpp:892-896`).
- **The families read bit views without writing them out.** The value reader reads a closure or cast
  view as a two-valued operand over its bits (`src/math/Values.hpp:447-492`, `:612-619`), so the map, zip
  and reduce families take them as they are; `stored_magnitudes` reads their cells (`Reductions.cpp:736-746`);
  the derived algebra relates them by their set value (`DerivedAlgebra.hpp:84-91`). Only a write materializes them.
- **Materialization bypasses the shared layers.** A write calls `materialize_in_place` -> `packed(false)`
  (`BitClosureMatrix.hpp:280-316`, `:456-487`): the packed class made with `std::make_unique` (not
  `ObjectFactory`, no Cost, no plan of its own, only `Plan::place` through `initialize_storage`), rows
  written through `Layout::writable_row` on `ParallelFor` (raw, not the sink, no LongRun tick).
  `materialized_copy` of an already written view is a serial `set()` loop over n^2 / 2 elements, each
  through the write gate (`:215-223`, `:406-424`).
- A written view keeps C's bits as its mapper but answers `shared_mapper()` with its own values'
  storage (`:166-169`, `:361-364`); the derived cache skips a written view (`DerivedCache.hpp:72`).

### Classes, catalogue, views

- **The catalogue, counted** (`DTypeDispatch.hpp:152-168`): dense, triangular, diagonal, identity and
  symmetric for all 14 dtypes; antisymmetric for the 9 signed ones (int8-int64, float16/32/64,
  complex64/128); Hermitian and skew-Hermitian for complex64 / complex128. 83 (structure, dtype) classes,
  14 dense vectors, plus 4 `BitScaledMatrix` and 5 `BitClosure` instantiations. `BLOCK` is not in the
  catalogue: `visit_structure` throws for it (`:196`); a grid is made only by its constructor or
  `of_leaves`. The four symmetric structures are one template with a runtime `kind_`
  (`SymmetricMatrix.hpp:55`, `ClassOf` `:176-179`).
- **The marker bases form a chain**: `SymmetricMatrixBase : TriangularMatrixBase`,
  `AntiSymmetricMatrixBase : SymmetricMatrixBase`, `HermitianMatrixBase : AntiSymmetricMatrixBase`,
  `SkewHermitianMatrixBase : HermitianMatrixBase`, `SymmetricMatrix<T> : SkewHermitianMatrixBase`
  (`SymmetricMatrix.hpp:32-55`), and `BitClosureMatrix : AntiSymmetricMatrixBase, BitView`
  (`BitClosureMatrix.hpp:126`): every packed object is all four by C++ type, which is why every class
  question goes by tag (`ClassQuestions.hpp`), never by `dynamic_cast`.
- **Windows are O(1) for dense non-bool storage only.** `cls::typed_window` is dense and not bit
  (`ClassQuestions.hpp:288-290`); the indexing binding makes a `DenseMatrix<T>` over the same storage
  (`matrix_indexing.cpp:355-373`). A unit-step square window of packed float storage is a pending
  selection (`LinearAlgebra.cpp:629-633`); every other window is a copy (`packed_principal_window`,
  `window_copy` then `pack_as`, `gather`: `matrix_indexing.cpp:1203-1244`, `:1322-1346`; `block::cut`,
  `BlockOps.cpp:131-162`). Stepped slices of dense float storage are pending, others gathered. So slicing is O(1) metadata only in that case; transposing, conjugating and scaling always are. Vectors have no windows and no orientation (`VectorBase.hpp` `set_transposed` throws).
- **Integer and bool factors.** Float and complex classes take a factor as a view (`scaled_clone`);
  integer classes as a view through `int_scale_view` only while lazy is on (`ScalarOps.cpp:219-230`,
  identity always); bool storage through `two_valued` cast views. `DenseMatrix<bool>::multiply_scalar`
  returns a factor view of bits (`DenseBitMatrix.cpp:149-151`).
- **Hand-built clones that drop view state.** `MatrixBase.hpp:310-312` says the clone helpers are "one
  implementation for every class, so a hand-built copy cannot drop a flag". Exceptions:
  `TriangularMatrix<bool>::multiply_scalar` builds its view by hand and drops `view_origin`
  (`TriangularBitMatrix.cpp:222-229`); `SymmetricMatrix::clone` (`SymmetricMatrix.hpp:233-241`),
  `BitClosure::clone` and `BitScaledMatrix::clone` (`BitClosureMatrix.hpp:266-277`, `:442-453`) do not
  copy window offsets (harmless while only dense storage is windowed); `ObjectFactory::clone_matrix`
  sets no conjugation or window (`ObjectFactory.cpp:50-65`; `MatrixBase::clone` adds them after it,
  `MatrixBase.cpp:53-61`) and `clone_vector` no conjugation.
- **Element access** is a non-virtual counted wrapper over `element_as_*` virtuals
  (`MatrixBase.hpp:282-300`). `SymmetricMatrix<complex>::element_as_double` throws
  (`SymmetricMatrix.hpp:181-187`) where every other class returns the real part.
- **Product results are factor views.** The dense GEMM writes the product of stored values and sets
  the result's factor to the composed factors (`CpuMatmul.cpp:305`, `:445`, `:833`, `:895`, `:1007`,
  `:1040`). Matrix-vector products carry a view's factor to BLAS's alpha (`carried_factor`,
  `MatVec.cpp:795-801`) and retake the product on the view's values when the result is suspect
  (`carried_result_suspect`, `:802-830`): the one place the factor is applied after a sum, guarded.
- **`ViewValue.hpp` holds factor and conjugation, not transposition.** Transposition and windows are the access planner's and the
  readers' (`math/Access.hpp`, `Values.hpp`). It also owns the structural-zero rule
  (`view_changes_zero`), the Hermitian diagonal rule (`hermitian_diagonal`) and `compose_factors`.
- **Write policy.** `PersistentObject::WritePolicy { Free, ReadOnly, Order }` (`PersistentObject.hpp:59-86`):
  relation matrices are `ReadOnly` (`RelationMatrix.cpp:87`); a set made from a matrix is `Order`, whose
  unchecked writes clear `order_checked()` in the gate (`PersistentObject.cpp:143`). Not inherited by clones.
- **`view_origin`** (`PersistentObject.hpp:120-127`) tells two lazy views of one source apart for the
  transpose-pair rule; set fresh by `int_scale_view` (`ScalarOps.cpp:228`) and the `BitScaledMatrix`
  constructor (`BitClosureMatrix.hpp:348`), kept by clones, taken over by `assign` (`Destination.cpp:137`).
- **Copy on write, as built** (`PersistentObject.cpp:138-211`): the gate copies when the storage has
  another holder, is shared across a fork, or `admit_private_write` refuses a loaded file's private pages;
  the copy is placed by the trivial plan (`Plan::Outside`, not charged to the call) and filled by
  `ParallelCopy` (raw `memcpy` on the pool, not the sink); `ensure_unique_whole` makes a new, unfilled
  storage for a whole write so the sink keeps its explicit route. A copy has a new version (a new mapper).
  `hold_storage_uncounted` and `adopt_storage` (`PersistentObject.hpp:91-110`) let a vector's selection be
  written through its 1 x n row without copying the vector.
- `DTypeDispatch.hpp:351-352` mentions "a unit vector" that `visit_dense_vector` refuses: no unit-vector
  class exists (stale comment).

### Derived-value cache

- **Every key cached**:
  - through `derived_algebra::scalar`: `sum` (`Reductions.cpp:143`), `trace` (`:366`), `det`, `slogdet`
    (`Determinant.cpp:112`, `:137`), `norm` with `ord` (`Decompositions.cpp:1235`), `rank` with tolerance
    (`:1271`); `derived_algebra::vector`: `svdvals` (`:359`), `eigvals` (`:1358`), `eigvalsh` (`:1428`);
    `derived_algebra::inverse`: `inv` (`:775`).
  - `cached_matrix`: `cholesky` (`:211`); `cached_tuple`: `lu_factor` (`:242`, reused by `solve` and
    `det`), `lu` (`:265`), `qr` complete / reduced (`:311`), `svd` full / reduced (`:365`);
    `cached_pair`: `eig` (`:1281`), `eigh` (`:1364`); `cached<Held>`: `links` (`CausalMatrix.cpp:36`),
    `intervals|kmax|layers` (`:57`).
  - hand-written slots on the mapper: `extremes` (a transposed integer view under the untransposed
    key: `Reductions.cpp:529-566`), filled also while a result is written (`ZipFamily.hpp:276-300`
    `Bounds`, `record_extremes`); `magnitudes|dtype|structure` (stored values, any view:
    `Reductions.cpp:722-760`); the algebra's records under basis keys (`DerivedAlgebra.hpp:392-402`).
  - not cached: top-k eigen (`eig_topk`, `eigvals_arnoldi`, `eig_skew`: `Decompositions.cpp:962-1161`),
    `pinv` (`:1459`), chain ranks, `expm` / `sqrtm` / `logm`, `lu_factor_u`.
- **Keep rules.** Matrices and tuples are kept only when every part is in RAM and at most 64 MiB
  (`kMatrixEntryBytes`, `keepable`: `DerivedCache.hpp:130-137`); `cached_vector` applies no such rule
  (`:110-122`), so an eigenvalue vector in a file is held as long as the source storage.
- **Invalidation is the write gate only.** `bump_version` is called by `PersistentObject::gate`
  (`PersistentObject.cpp:160`), `take_state` when a family wrote into the destination's own storage
  (`Destination.cpp:135`), and `bump_version_whole` for sink writes. A non-const `data()` does not bump
  (`DenseMatrix.hpp:179`, `MemoryMapper.cpp:328-331`): a kernel that writes an existing object's storage
  without the gate leaves stale entries. Realizing a pending storage keeps the version and the entries.
- **Save and load.** `_derived_cache_export` writes the scalar kinds complex, slogdet, real, int,
  reduction and extremes (`bind_persistence.cpp:132-153`); magnitudes, interval counts and the algebra's
  records are not saved. `_derived_cache_export_objects` writes M, V, VM, MM, VMM, MVM and E (the links'
  lists) as payload sections (`:204-248`). Load imports them only into the same engine build, each behind
  a `CacheCheck` (the payload checksum, run at the first use: `persistence.py:640-675`). A bit view saves
  no derived values (`persistence.py:302`); a causal set's are its causal matrix's (`:299`).

### Block matrices

- **A grid's cache is per object, not per grid.** `BlockMatrix::clone`, `of_leaves` and the constructors
  all reach `init_storage` -> `initialize_storage(0, ...)`, a new 0-byte `MemoryMapper`
  (`BlockMatrix.cpp:103-128`). So `G.T`, `2 * G`, `resolved()` and every clone have their own version
  and an empty cache: the derived algebra never relates G and G.T; a grid's derived values hold
  for the same object only.
- **`resolved()` of a plain grid is a full clone** (`BlockMatrix.cpp:165-166`: O(leaves) clones and a new
  mapper), and `row_partitions`, `col_partitions`, `block_rows`, `block_cols`, `get_block` and
  `refine_partitions` call it on every access (`bind_block.cpp:56-102`).
- **Leaf products can be pending.** `block::matmul` sends a single dense float inner term to
  `leaf_product` -> `dispatch_matmul` -> `lazy_product` (`dense_product_sum` needs two terms or more:
  `LinearAlgebra.cpp:1624`); pickling realizes deferred leaves (`bind_matrix.cpp:939-941`). Sums of terms are eager:
  `added` opens a `Destination` on the accumulator (`BlockOps.cpp:116-123`), so `lazy_zip` declines and
  the sum is written into the tile.
- **Two grid-dtype rules**: `promote_dtypes` / `block_dtype` at construction (`BlockMatrix.cpp:48-59`),
  `result_dtype` with a uint64-fits-int64 scan (`extremes`) for results (`BlockOps.cpp:82-94`).
- **`writable_leaf` converts the whole leaf** to write one element: to the grid's dtype, and to dense
  when the class cannot hold the element (`BlockMatrix.cpp:263-265`).
- **The refinement** is `refine` (`BlockOps.cpp:45-53`, internal); the public `refine_partitions` lives in
  `bind_block.cpp:91-102` and cuts each new block with `block::cut`, which copies a non-dense leaf's part.
- **Leaf products by shape**: a grid times a column or a row with a float result goes through the
  leaf's matrix-vector product (`leaf_product`, `BlockOps.cpp:105-114`), so a causal leaf keeps its bits.
- Entries that lower onto leaves with `block::tilewise`: element-wise (`Elementwise.cpp:396`), compare
  (`Compare.cpp:120`), bitwise and not (`Bitwise.cpp:42`, `:66`), binary functions
  (`BinaryFunctions.cpp:231`), where and clip (`Select.cpp:94`, `:134`), scalar ops and negate
  (`ScalarOps.cpp:341`, `:619`), power and unary math (`ElementwiseMath.cpp:414`, `:455`), round, clip,
  nan_to_num, angle (`ElementwiseParams.cpp:164-244`), convert (`Conversions.cpp:144`), `real_parts` for
  the eigensolvers (`Decompositions.cpp:1004`), `multiply_scalar` (`BlockMatrix.cpp:274-282`); products via
  `block::matmul` (`LinearAlgebra.cpp:818`, `MatVec.cpp:984`, `:1372`); symmetry checks via
  `mirrored_tiles` (`StructureChecks.cpp:209`). Everything else reads the grid through the value reader.

### Destinations

- **Every taker**: `ZipEntry.hpp:178` (zip family), `MapFamily.hpp:203` (map family), `StreamFamily.hpp` (`stream::run`)
  (scans), `mm_dense_result` through `Destination::Aside::take` (`LinearAlgebra.cpp:73-82`, `:1293`),
  `BlockOps.cpp:119` (grid sums), `sum_of_product_blocks`, which uses a `Destination` to recycle its
  per-block scratch matrices (`Reductions.cpp:257-262`), the save sections (`bind_persistence.cpp:431`,
  `:480`) and Python's `_Destination` (`bind_matrix.cpp:536-550`, used by `inplace.into`,
  `_internal/api/inplace.py:42`). `Aside` holders (nothing inside takes the destination):
  `ZipEntry.hpp:117`, `convert_operand` (`Conversions.cpp:138`), `BinaryFunctions.cpp:200`,
  `ValueBounds.cpp:219`, realization (`MemoryMapper.cpp:439`).
- `writable_in_place` asks `is_private()`, which realizes a pending destination first
  (`Destination.cpp:20-26`). `A @= B` is `A = A @ B` (`inplace.py:12-13`).

## Adoption

Columns as in the [[internals/Architecture|engine map]], section 4. "n/a" where the question does not arise for the routine.

| Routine (entry, file) | dtype | class | reads | plan | sizes | writes | scratch | progress | lazy/derived |
|---|---|---|---|---|---|---|---|---|---|
| float / complex `k * A`, `A / k` (`multiply_scalar` -> `scaled_clone`, `ScalarOps.cpp:606-611`) | yes | yes (class kept) | n/a (O(1)) | n/a | n/a | n/a | n/a | n/a | n/a: a view, its derived values derived by the algebra |
| integer `k * A` (`int_scale_view`, `ScalarOps.cpp:219-230`) | yes (value bounds pick when it is a view) | yes | n/a | n/a | n/a | n/a | n/a | n/a | part: a view only while lazy is on (`:222`) |
| `A.T`, `A.conj()`, `A.H` (`transpose`, `transposed_clone`) | yes | yes (symmetric family conjugates / negates the factor, `SymmetricMatrix.hpp:221-231`) | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| dense window `A[i:j, k:l]` (`matrix_indexing.cpp:355-373`) | yes | yes | n/a | n/a | n/a | n/a | n/a | n/a | part: no derived values for windows (`DerivedCache.hpp:68`) |
| packed or stepped selection (`lazy_selection`, `LinearAlgebra.cpp:625-656`) | yes | part: dense result fixed (`:641`) | recipe | no: none at creation; the gather's at realization | n/a | pending | n/a | n/a | yes: pending; not under the lazy switch (no `lazy_enabled` check) |
| other windows (`packed_principal_window`, `window_copy` + `pack_as`, `gather`; `matrix_indexing.cpp:1203-1244`) | yes | part: packed principal windows keep the class, others dense | part: `window_copy` row reads (`Gather.cpp:2247`) | part: the gather's | own | part: raw (`pack_as`) | vector | blocking | n/a |
| element read `A[i, j]` (`element_as_*`, `pending_product_element`) | yes | n/a | own (one element; pending product: its operands' row and column, `LinearAlgebra.cpp:559-571`) | no | n/a | n/a | n/a | n/a | yes: reads the recipe for the first reads |
| element write `A[i, j] = x` (`set` -> `ensure_unique(runs)`, `DenseMatrix.hpp:116`) | yes (NumPy's cast) | part: a structural zero refused or the grid leaf made dense (`BlockMatrix.cpp:263-265`) | n/a | part: the copy placed by `Plan::Outside` (`PersistentObject.cpp:176`) | n/a | part: raw element store, the copy by `ParallelCopy` (`:208`) | n/a | n/a | yes: bumps the version (`:160`) |
| closures `C +- C.T`, `2C - 2C.T`, shifts `C +- cI` (`try_bit_closure`, `try_view_closure`, `bit_shift`, `Elementwise.cpp:47-175`) | yes (result dtype from the promotion table; shift values from a 3 x 3 probe `:144-175`) | yes | n/a | n/a | n/a | n/a | n/a | n/a | yes: views over bits, keyed with `cell_key` |
| cast views `k * C` (`map::two_valued_as`, `MapFamily.hpp:598-625`) | yes + bounds | yes | n/a | n/a | n/a | n/a | n/a | n/a | yes |
| bit-view write or `materialize` (`materialize_in_place`, `packed`, `materialized_copy`; `BitClosureMatrix.hpp:215-316`, `:406-487`) | yes | yes | own: `Layout::stored_row` of C | no: no Cost; `Plan::place` only through `initialize_storage` | n/a | no: `writable_row` raw; a written view's copy by `set()` per element | n/a | no: `ParallelFor`, no LongRun tick | n/a |
| lazy product `A @ B` (`lazy_product`, `LinearAlgebra.cpp:325-357`) | yes (`promotion::resolve`; path count dtype by n) | yes (`resolve_product_structure`) | recipe | no at creation; the eager product's plan at realization | n/a | pending | n/a | n/a | yes: depth 8, size floor, lazy switch; ignores an open destination |
| lazy `A + B`, `A - B`, `A * B` (`lazy_zip`, `Elementwise.cpp:527-578`) | yes + bounds (`:551-563`) | yes (`zip::result_class`) | recipe | no at creation | n/a | pending | n/a | n/a | yes: declines under a destination |
| lazy `abs` (`lazy_abs`, `ElementwiseMath.cpp:429-450`) | part: float32 / float64 only | yes (`pattern::unary_result`) | recipe | no at creation | n/a | pending | n/a | n/a | yes |
| lazy `astype` (`lazy_cast`, `Conversions.cpp:116-133`) | yes (given) | yes | recipe | no at creation | n/a | pending | n/a | n/a | yes |
| window being saved (`deferred_write_out`, `Conversions.cpp:185-190`) | yes | part: dense fixed | recipe | yes: the save's `entry_plan` (`bind_persistence.cpp:426-428`) | n/a | sink: into the section via `Destination` | n/a | n/a | part: depth counted, never capped (`:188`); not under the switch |
| relation matrix (`order::relation_matrix`, `RelationMatrix.cpp:74-89`) | n/a (bool) | yes (strict bit triangle) | recipe (pair test, `TriangularBitMatrix.cpp:152`) | part: `Plan::derived_fits` for planned builds (`RelationMatrix.cpp:250-256`) | n/a | `materialise` (sink) | n/a | build notice | yes: pending; not under the switch |
| realization (`MemoryMapper::ensure` / `realize`, `MemoryMapper.cpp:377-441`) | n/a | yes: checked against the plan (`LinearAlgebraShared.hpp:101-106`) | n/a | part: `Plan::Outside`, the eager call plans itself | n/a | the eager call's | n/a | the eager call's, GIL released by the runner | yes: keeps the producer's derived values, keeps the version |
| reads of a recipe (`pending_*_view`, `elementwise_rows`, `make_rows`, `made_rows`) | yes | n/a | part: `made_rows` feeds `io::StoredRows`; pending products read their operands through their own routes | part: `entry_plan` declares a pending sum's operands, not a pending product's (`EntryPlan.cpp:27-31`) | own: the consumers' | n/a | part: `make_rows` raw buffers | n/a | yes |
| derived scalars (`derived_algebra::scalar` / `cached`) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | yes: exact key, then records |
| derived objects (`cached_matrix`, `cached_tuple`, `cached_pair`, `cached_vector`) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | part: `cached_vector` has no keep rule (`DerivedCache.hpp:110-122`) |
| value-range slots (`extremes`, `stored_magnitudes`; `Reductions.cpp:520-760`) | n/a | n/a | yes (value reader, or measured while written) | n/a | n/a | n/a | n/a | n/a | part: hand-written get / put beside `cached_if`, no store counter for magnitudes |
| derived export / import (`bind_persistence.cpp:132-292`) | n/a | n/a | n/a | n/a | n/a | yes: objects as sections through the section writer | n/a | n/a | part: magnitudes, interval counts and records not saved |
| save of a pending result (`_save_pending`, `bind_persistence.cpp:409-442`) | yes | yes | recipe | yes (`entry_plan("save")`) | n/a | yes: into the section through `Destination` | n/a | the eager call's | yes |
| in place / `out=` (`Destination::take`, `assign`; `Destination.cpp`) | yes (no casting, `inplace.py:47-60`) | yes | n/a | n/a | n/a | yes: the family writes into the destination's storage, else O(1) state transfer | n/a | n/a | part: a pending result is realized by `adopt_storage` (`PersistentObject.cpp:192`) |
| copy on write (`gate`, `copy_storage_now`; `PersistentObject.cpp:138-211`) | n/a | n/a | n/a | part: `Plan::Outside` placement, not the writing call's plan | n/a | no: `ParallelCopy` raw | n/a | no: blocking copy | yes: new version |
| `BlockMatrix(...)`, clone, `resolved()` (`BlockMatrix.cpp:61-180`) | part: own fold `promote_dtypes` (`:48-53`) | yes | n/a | n/a | n/a | n/a | n/a | n/a | part: each object a new 0-byte storage, no shared cache (`:103-128`) |
| grid element-wise (`block::tilewise`, `BlockOps.cpp:181-210`) | part: `result_dtype` scans uint64 leaves (`:82-94`) | yes (per leaf, the entry's own) | yes (each leaf's entry) | yes (each leaf's entry) | the leaf entries' | the leaf entries' | n/a | the leaf entries' | n/a: per-leaf results eager (not through `add`) |
| grid product (`block::matmul`, `BlockOps.cpp:212-260`) | part: as above | yes | yes (each leaf product's) | yes: per term (`dense_product_sum` makes its result under the first term's plan) | the leaf products' | the leaf products' | n/a | the leaf products' | part: a single-term leaf may be a pending product |
| grid element write (`writable_leaf`, `BlockMatrix.cpp:252-267`) | yes (grid dtype) | part: the leaf converted to dense to hold one element | n/a | n/a | n/a | part: a whole-leaf `convert` for one element | n/a | n/a | yes: the grid's write gate |
| `refine_partitions` (`bind_block.cpp:91-102`) | yes | part: cut non-dense leaves copied dense or packed (`BlockOps.cpp:150-161`) | part: `window_copy` | no | n/a | part: copies | n/a | n/a | n/a |
| `ObjectFactory::create_matrix` / `make_matrix` | yes (catalogue) | yes | n/a | yes: `initialize_storage` -> `Plan::place` | n/a | n/a | n/a | n/a | n/a |

## Key call paths

- **`2 * A`** (float): `multiply_scalar` -> `scaled_clone`: O(1), a factor in the view state, read
  by `ViewValue.hpp` (`view_value`).
- **`C + C.T`** of a causal matrix: `try_bit_closure` (`Elementwise.cpp`) -> a `BitClosureMatrix`
  over C's bits; the families read it as a two-valued operand (`Values.hpp`); a write
  materializes it (`materialize_in_place`).
- **`P = A @ B`** then `P @ x`: `lazy_product` -> `pending_result` -> `MemoryMapper::pending`
  (`ProductRecipe`); `matrix_vector_multiply` reads the recipe (`A (B x)`) and never realizes P.
- **`P[0, 0]`, `P.diagonal()`**: `pending_product_element` / `pending_product_diagonal` from the
  operands' rows; past the read count the product is computed (`ensure`).
- **`pc.det(A)` twice**: `derived_algebra::scalar("det")` -> `cached` under `view_key` on A's
  storage; a write (`PersistentObject::gate` -> `bump_version`) drops it.
- **`A += B`**: `inplace.into` -> `_Destination(A)` -> `zip::run` -> `Destination::take` (A's own
  storage when class, dtype and shape match) -> `_assign`.

## Where to read more

- Objects: `include/pycauset/core/PersistentObject.hpp` (the write gate and policy, read its comments),
  `include/pycauset/matrix/MatrixBase.hpp` (clone helpers), `include/pycauset/core/DTypeDispatch.hpp`
  (the catalogue), `include/pycauset/core/ClassQuestions.hpp`; [[internals/Memory and Data|Memory and Data]];
  `documentation/project/protocols/Adding Types.md`.
- Bit views: `include/pycauset/matrix/BitClosureMatrix.hpp` (the contract at the top); `LAZY.md` L2.
- Pending storage: `include/pycauset/core/MemoryMapper.hpp:152-196`, `include/pycauset/core/LazyRecipe.hpp`,
  `src/math/LinearAlgebraShared.hpp:66-111`, `include/pycauset/math/LinearAlgebra.hpp:24-132` (every recipe,
  view and rows type), `include/pycauset/order/RelationMatrix.hpp`; `documentation/dev/design/LAZY.md` L3, L5;
  the guide [[guides/Lazy Evaluation|Lazy Evaluation]].
- Derived values: `include/pycauset/math/DerivedCache.hpp`, `include/pycauset/math/DerivedAlgebra.hpp` (the
  table at the top is the algebra); `documentation/dev/design/DERIVED_CACHE.md`.
- Grids: `include/pycauset/matrix/BlockMatrix.hpp`, `include/pycauset/math/BlockOps.hpp`;
  [[internals/Block Matrices|Block Matrices]]; `documentation/dev/design/BLOCK_MATRICES.md` §6, §8.
- Destinations: `include/pycauset/core/Destination.hpp` (the contract at the top), `python/pycauset/_internal/api/inplace.py`;
  `MEMORY_PLAN.md` §3.6.
- View rule: `include/pycauset/math/ViewValue.hpp`.
