# N.1b: one declarative normaliser (design, session 11)

Status: steps 1, 2, 3, 5 and 6 done (session 11); step 4 (reductions) mostly done: structured
extremes from stored rows, closure and cast-view rules, complex vectors in flat parallel chunks
(session 11); left: the bool sums count in int8 (F1.4b, see PLAN). Maintainer (session 11): keep N.1b, "the fastest setup
possible, even if that takes more time".

## Why

Each operation entry (`src/math/*.cpp`) repeats the same four steps by hand:

1. value bounds (integer results that must not wrap): `bounded_elementwise`, `bounded_scalar`,
   `bounded_matmul`;
2. normaliser rules, each written for one operation: `transposed_pair`, `lower_pair`,
   `identity_pair`, `bit_shift`, `try_bit_closure`, "a bit view is packed first" (session 11),
   "a transposed antisymmetric operand is a -1 factor";
3. kernel choice by `dynamic_cast` chains, each kernel re-checking its own contract
   (`reads_as_stored`, `tile::bulk_readable<T>`, `is_plain`, `whole_plain`, ...);
4. a generic fallback (`rows_binary`, the int64 / double wide readers).

Session 11's speed work kept finding the same gap in new places: an operand the kernel could
read natively (a transposed dense, a factor of -1, a bool symmetric, a closure) fell through to
step 4 because one operation's chain did not list it. Sixteen fixes of that shape are in LOG.md
(session 11). The cure is to state each kernel's contract once, as data, and let one normaliser
bring any operand to the cheapest contract a kernel accepts.

## The pieces

```cpp
// include/pycauset/math/Normaliser.hpp
enum class Layout : uint8_t {        // what the kernel reads
    DenseRows,        // DenseMatrix<T>, row-major (window and transpose per `reads`)
    PackedUpper,      // TriangularMatrix<T> / SymmetricMatrix<T> stored rows
    Diagonal,         // DiagonalMatrix<T>
    BitsDense,        // DenseMatrix<bool> words
    BitsTriangle,     // TriangularMatrix<bool> words (a causal matrix)
    Tiles,            // anything tile::read_tile<T> reads (the generic bulk reader)
};
struct Reads {        // view flags the kernel applies itself
    bool transpose, window, unit_factor /* +-1 */, real_factor, int_factor, conj;
};
struct Contract { Layout layout; DtypeRule dtype; Reads reads; };

// The operand brought to a contract: the original when it already fits, otherwise the cheapest
// of (in order) materialize a bit view -> fold the view (write_out) -> convert keeping structure
// -> convert dense. `held` owns any copy.
struct Operand { const MatrixBase* m; std::unique_ptr<MatrixBase> held; };
std::optional<Operand> normalise(const MatrixBase& x, const Contract& c, DataType dt);

// One operation: an ordered rule list (structure and identity rules, value bounds) and an ordered
// kernel list. The first rule that returns a result wins; otherwise the first kernel whose
// contracts both operands can be normalised to, at the lowest conversion cost.
struct Operation {
    const char* name;
    std::span<const Rule> rules;
    std::span<const Kernel> kernels;  // each: contract_a, contract_b, result structure, fn
};
std::unique_ptr<MatrixBase> run(const Operation&, const MatrixBase& a, const MatrixBase& b);
```

Costs the normaliser compares (per operand): 0 as is; O(n^2 / 64) bit work; O(stored) packing;
O(n^2) typed copy. A conversion before an O(n^2) kernel doubles its cost (Adding Operations §6),
so a kernel that reads the view natively always wins a tie.

## Migration, in order (each gated by the atlas paths and TIMING.md: no cell slower)

1. Element-wise `+ - * /` (`elementwise_entry`, `CpuElementwiseKernels.hpp`): rules = value bounds,
   transposed pair, lower pair, identity pair, bit closures / shift; kernels = bit triangles
   (4-value table), packed same-layout, symmetric family rows, dense SIMD, dense strided, tiles.
2. Comparisons and bitwise ops (`Compare.cpp`, `Bitwise.cpp`): kernels = bit words (dense /
   triangle), same-dtype tiles, scalar tiles.
3. Scalar ops (`ScalarOps.cpp`): the view rules (O(1) factor views) stay rules; kernels as 1.
4. Reductions (`Reductions.cpp`): extremes / sum / trace kernels = dense, packed, bits.
5. matvec / vecmat (`LinearAlgebra.cpp`, `CpuSolver.cpp`): packed kernel templated on the
   storage type (float32 / complex64 structured operands are written out today).
6. Rewrite `documentation/project/protocols/Adding Operations.md` §1-4 around it: a new
   operation declares its rules and kernels; nothing else.

## Not in scope

Matmul keeps its rule chain (R1-R5, F-080) until 1-5 are done; it is the model the table
generalises, and its kernels' contracts move into the table last.
