# R2: the operator layer (design, for the maintainer's approval)

R2.md §1 (2026-12-07) and §3.2: rework the dispatch layer behind dtype x structure class x view,
"smarter about it", broad support kept. R2.md §1 (2026-12-08): element-wise math functions are
a must and come through this layer. This page is the design; nothing in it is built yet.

## 1. Where we are (measured 2026-12-14, branch r2)

- **Correct everywhere.** The atlas has 103,721 cells: 66,239 answer, all equal to NumPy, 0
  wrong, 0 NumPy round trips, 0 generic per-element paths; 635 write their input out first.
- **Expensive to extend.** The operation code (src/math, src/compute/cpu, include/pycauset/math)
  is 26,100 lines, with 167 named kernels and about 250 `dynamic_cast`s choosing between them.
  `LinearAlgebra.cpp` alone is 4,084 lines. The heaviest objects are per-dtype instantiations
  (Conversions 4.7 MB, ViewRead* 1.5-2.2 MB each, Compare* 1.8-2.3 MB, the ten CpuElementwise*
  and sixteen ScalarKernels* units 0.8-1.3 MB each).
- **Each family carries its own copy of the same four steps**: value bounds; structure rules
  written for that operation (transposed pair, lower pair, identity pair, bit closures, "a bit
  view is packed first"); a `dynamic_cast` chain choosing a kernel whose contract it re-checks;
  a generic fallback (NORMALISER.md, "Why"). R1's late bugs lived in the interactions of these
  copies (R2.md §3.2), and session 11 fixed sixteen cases of "the kernel could read this
  operand but this operation's chain did not list it".
- **What the workloads touch** (R1.md §3, run at n = 4,000 with the kernel trace): bits
  (`cpu.matmul.bit_triangular`, `cpu.matvec.bit`), bit closures (`cpu.matvec.bit_closure_block`,
  `complex_closure`), the order layer's families, BLAS on float64 / complex64 / complex128
  (eigensolvers), and element-wise ops on int8 counts and bits (`cpu.add.i8`,
  `cpu.compare.bits`). Everything else the atlas covers is parity, not workload.
- **A new element-wise operation today** (exp, log, sqrt, abs, `M ** k`) would need a kernel set
  per structure, a view story per kernel, a storage-tier story and its own structure rules: the
  same work again for every function. That is the cost this design removes.

## 2. The design in one paragraph

Every operand is read through **one value reader** that hands a kernel spans of logical values
(the view rule of ViewValue.hpp applied, converted to the kernel's compute type) together with
the operand's **pattern** (which elements are stored and which are structural zeros). Every
operation is **declared** once: its result dtype (NumPy's rule, value bounds), its algebra (what
it does to 0, to a transpose, to a sign), and one **kernel per family** written over spans,
with the operation a template argument of the innermost loop. A planner, the same idea as the
order layer's, picks the cheapest way to bring each operand to a span: zero copy when the
storage already is the span (the fast cells), a converted tile in cache otherwise. The fast
cells are not special code: they are the cells where the reader's copy is skipped.

## 3. The pieces

### 3.1 Value reader (`src/math/Values.hpp`)
```cpp
// A tile of an operand's logical values in compute type C, rows [i0, i1), columns [j0, j1).
// Zero copy when the operand is stored in C with no view a span cannot carry (`direct`);
// otherwise filled from storage into a PoolScratch<C> (view rule applied once per element).
template <typename C> struct Span { const C* p; int64_t row_stride; bool direct; };
template <typename C> Span<C> values(const MatrixBase& m, Tile t, core::PoolScratch<C>& scratch);
```
- One implementation per storage layout (dense rows, packed upper, diagonal, bits, closures and
  lazy products through their own tile producers), each templated on C. It replaces
  `read_rows` / `read_wide` (three wide types), `tile::read_tile<T>` and the kernels' private
  readers. The view rule stays `view_values` in ViewValue.hpp; nothing re-derives it.
- Compute types: bool-as-bits, int8 / int16 / int32 / int64, float32, float64, complex64,
  complex128 (the fast tier, TIERS.md). Storage-tier dtypes are read into their compute dtype
  by the same reader (TIERS.md's rule, without a separate widening copy).
- A window of a structured class, a transposed packed triangle, a conjugated or scaled view:
  all readable tile by tile. The 635 "written out first" cells become tile reads, and the
  normaliser's write-out (`rows_operand`) goes away.

### 3.2 Pattern and structure algebra (`src/math/Pattern.hpp`)
- `Pattern { Dense | Upper(strict?) | Lower(strict?) | Diagonal | Identity | Mirror(sign,
  conj) | Bits }`, read from the class and the view once per call (a transposed upper is
  Lower; a symmetric is Mirror(+1), antisymmetric Mirror(-1), Hermitian Mirror(+1, conj)).
- An operation declares its algebra as data:
  - unary: `f(0)` in the result dtype (0, or not), parity (odd, even, neither), whether
    `f(conj z) = conj f(z)`;
  - binary: the result pattern from the two operand patterns (today's StructureResolver,
    moved here as a table).
- The result class follows: a function with `f(0) = 0` keeps Upper / Lower / Diagonal; an odd
  one keeps antisymmetric; an even one turns antisymmetric into symmetric; `f(0) != 0` gives
  Dense. The kernel then runs over the stored support only (a triangle's n(n+1)/2 values, a
  diagonal's n).
- Two-valued operands (bits, a scaled bit view `k * C`, an identity) map to two values: `f(k * C)`
  is `f(k) * C` as an O(1) view when `f(0) = 0` (`sqrt(2 * C)` costs nothing), and a Dense
  fill otherwise. This is one rule, not a kernel per function.

### 3.3 Operation declarations and the entry (as built)
The `Operations.cpp` table of `UnaryOp` / `BinaryOp` structs first proposed here was not built:
a declaration is the operation's functor and its algebra, and its entry function runs the shared
steps. What an operation declares:
- a functor in its family (MapFamily.hpp, ZipFamily.hpp, ReduceFamily.hpp: `accepts<C>` for the
  compute types it has a loop for, `operator()` on one value);
- its structure algebra: `pattern::Algebra` for a map (Pattern.hpp: the value at zero, parity,
  conjugation, branch cuts), a `BinaryAlgebra` for a zip (core/StructureResolver.hpp: which
  result class each pair of operand classes gives);
- its dtype rule: a `promotion::resolve*` call (widened by value bounds for integers).

The entry function then runs, once for every operation of its family, the shared steps: result
dtype, result class from the algebra, the O(1) rules (identity operands, two-valued operands, the
factor views), memory for the result, then the family loop over tiles in parallel
(`ParallelFor`, Ctrl-C and progress, `OperationName`). For the zip operations these steps are one
file, ZipEntry.hpp. Adding Operations.md is the procedure.

### 3.4 Family kernels
One templated loop per family, the operation a functor template argument of the innermost
loop only (CLAUDE.md; the zip family's functors):
- **map** (unary element-wise: negation, the math functions, casts, `abs`, `isnan`, `M ** k`);
- **zip** (binary element-wise: `+ - * /`, `//`, `%`, comparisons, bitwise, `minimum`,
  `maximum`, `where`);
- **reduce** (sum, prod, min / max, argmax, any / all, count_nonzero; exact accumulators where
  the result dtype asks, ExactSum.hpp);
- **products** stay as they are: BLAS, the bit kernels and the order layer's families are the
  workloads and already one route per question.

Per family, the bit-word kernels (bool operands as 64-bit words: AND / OR / XOR / NOT,
comparisons of bits, bool counts) are the second instantiation of the same loop over `uint64_t`
words, chosen once per call when every operand is Bits.

### 3.5 Python
- `__array_ufunc__` answers for the element-wise ufuncs PyCauset implements (list in §5) and
  returns `NotImplemented` for the rest, so NumPy raises its TypeError: no matrix is pulled into
  RAM, as today. `pc.exp`, `pc.log`, ... are the same entries.
- `out=` (a PyCauset matrix of the result's class, dtype and shape) and `where=` (a bool matrix)
  are accepted; anything else raises.
- `M ** k` is element-wise as in NumPy (map with a power functor; an integer `k >= 0` on an
  integer dtype under value bounds, like `*`).

### 3.6 Dtype rules (`include/pycauset/math/DtypeRules.hpp`)
What a dtype *is* lives in one place: `rules::Rules<T>`, a rulebook per compute type. It holds
the dtype's kind (bool, signed, unsigned, real, complex), its magnitude and accumulation types,
and its arithmetic as NumPy defines it (wrapping integers, complex products and quotients,
lexicographic complex order with the nan rule, `isnan`, `|x|^2`, scaled reads).

- Family kernels and functors ask the rulebook and hold no dtype branches.
- Type branches are allowed only in the rulebook, ScalarUtils.hpp, the value reader (Values.hpp,
  ViewValue.hpp), promotion and the one entry (DTypeDispatch.hpp). That covers `if constexpr` on
  a type trait, `switch (DataType)` and `dynamic_cast`.
- `tools/check_dispatch.py` counts all three in CI. Its baseline (`tools/dispatch_baseline.json`)
  only goes down, and each migration lowers it.
- Mixed pairs convert per tile in the reader. Products (BLAS, the eigensolvers, CpuSolver, bit
  products, the order layer) keep their own paths.
- A new dtype is a rulebook entry plus its reader and promotion rows. `tests/test_dtype_rules.cpp`
  pins each rule per dtype against NumPy's values.
- Speed gate: no workload slower. Rules that sit in a loop are force-inlined and take complex
  values by reference, because by value cost the extremes scan 15%. The complex order is
  branchless.

**Shelved (kept, not grown): complex32 (`complex_float16`).** It still builds, its tests still
run and its conversions stay exact. It gets no kernel, rulebook or speed work, and the
benchmarks skip it. Reasons:
- NumPy has no complex32, so the oracle cannot check it. It exports as complex64.
- No BLAS or LAPACK routine takes it, so linear algebra widens it to complex64 first.
- No hardware has half-precision complex arithmetic, so every operation computes in complex64.
  It saves memory and nothing else.
- Causal-set work has no use for it.

Every other dtype has a NumPy counterpart and stays in the gate, including the unsigned
integers and float16. To unshelve complex32, give it a rulebook test row and benchmarks.

How to add an operation on this layer, and what to do when no family fits:
`documentation/project/protocols/Adding Operations.md` §2-3 (the families are locked by
`tools/check_dispatch.py`).

## 4. What stays, what goes

| Stays | Goes (replaced by the reader, the declarations and three families) |
|---|---|
| ViewValue.hpp (the view rule), the classes and their storage | `read_rows` / `read_wide`, `tile::read_tile`, ViewRead* (4 units) |
| promotion::resolve, ValueBounds, the derived-value cache | per-operation structure rules (`transposed_pair`, `lower_pair`, `identity_pair`, ...) |
| BLAS / LAPACK paths, eigensolvers, the block Krylov solver | CpuElementwise* (10 units), ScalarKernels* (16 units), CompareKernels' per-op copies, Bitwise's loops |
| the order layer, bit products, closures (they become pattern Bits / Mirror producers) | `Normaliser.cpp` and the four hand-written steps in each entry |
| the atlas (now gated per family) | the uint / half branches left in kernels (TIERS.md steps 4 and 6 finish by deletion) |

Expected size: the element-wise, scalar, comparison and bitwise code (about 8,000 lines in
37 units today, with the element-wise entry of LinearAlgebra.cpp) becomes three families plus the reader. I will measure lines, object sizes and
compile memory after each step rather than promise a number.

## 5. Element-wise math: the first piece on the new path

Built first because it is new: nothing old has to keep working while it lands, and it proves the
reader, the declarations and the map family before any existing operation moves.
- Functions: `abs`, `negative`, `positive`, `sign`, `sqrt`, `cbrt`, `square`, `reciprocal`,
  `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sin`, `cos`, `tan`, `arcsin`,
  `arccos`, `arctan`, `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh`, `floor`, `ceil`,
  `trunc`, `rint`, `conjugate`, `isnan`, `isinf`, `isfinite`, `signbit`, and `M ** k`; real /
  imag / angle as functions.
- Dtypes: NumPy's (`exp` of int8 or bool is float16, of int16 float32, of int32 / int64
  float64; `abs` of complex64 is float32). float16 results are computed in float32 and rounded
  once, as NumPy does.
- Classes: §3.2. Causal bits: `abs(C)` is C, `sqrt(2 * C)` is a view, `exp(C)` is dense.
- Values: exact where IEEE makes them exact (`abs`, `sqrt`, `square`, `floor`, `ceil`, `trunc`,
  `rint`, `sign`, `reciprocal`, the predicates). The transcendental functions cannot match NumPy
  bit for bit on every machine: NumPy itself uses SIMD kernels that differ from the C library by
  up to 3 units in the last place (measured here, NumPy 2.5.3 on AVX-512 against glibc:
  exp 9,316 of 200,000 values differ by 1 ulp, tanh 2 ulp, cbrt 3 ulp; float32 exp differs from
  the rounded float64 value in 79,000 of 200,000). The question in §7 is which functions we use.
- Gate: the atlas gains the map family (every function x dtype x class x view, values within
  the agreed tolerance, dtypes and classes exact); timing against NumPy on dense float64 /
  float32 at n = 4,096 and on the workload classes.

## 6. Migration (each step gated: atlas 0 wrong, the workloads no slower, nothing absurdly slow)

1. Reader and patterns (3.1, 3.2) with their own tests; no caller changes.
2. Element-wise math (§5) on the map family: new API, nothing replaced.
3. Unary operations onto map: negation, `A + s` / `A * s` / ... (ScalarOps.cpp's kernels; the O(1)
   factor views stay rules), casts (`astype`, the Conversions kernels). Done for the scalar ops,
   negation and the casts that went through them (ScalarKernels* deleted). The scalar ops' views
   ask the shared layer: a factor view where the map's algebra keeps the class
   (`pattern::keeps_class`) and the fold is exact, a two-valued operand through `map::two_valued`;
   no class casts, and the exact 64-bit results are the map in int64 / uint64. Then every cast:
   `astype` is the map of `map::Identity`, read straight into the result's type (a dense result
   of the compute type is written by the reader itself). Conversions.cpp's cast loops, packed half
   casts, float-to-uint64 rule and the unsigned / half detours deleted.
   Then the class rules: a class the target dtype does not offer is dense (`unary_result`), a
   Hermitian diagonal read as a real type is the real part of its rule value (`patch_hermitian`),
   and a diagonal result is the diagonal's span or the identity's one value, halves included (the
   map's diagonal path), so the diagonal / identity cast helpers, the half and Hermitian
   detours and the dense-then-repack cast are deleted. Then the write-outs: the reader reads the
   symmetric family's rows a tile at a time (the lower half through 32 x 32 tiles of the packed
   rows; since move 13 the access planner's mirror pieces, `planned_rows`, as a transposed triangle's), the map runs a two-valued operand (causal
   bits, `k * C`, a closure) along its bit runs (`Reader::bit_run`, a closure's lower half from
   C^T's bits, `values::lower_bits`) with f of its two values picked per bit, a dense result of
   a diagonal or an identity is zeroed storage and its diagonal, and a copy under 2 MiB runs on
   one thread; so the packed and closure write-outs, the bit-view repack and the diagonal
   write-out are deleted. Then the bool write-out: a bool matrix's values as dense bit words
   are the reader's `values::bit_words` (RawRows.hpp; Gather.cpp), for any rows and a column run:
   bit storage a stored row at a time through one row copy (`row_window`, which pack_as's dense
   bits into a bit triangle uses too), a transpose by 64 x 64 bit block transposes, a bool
   symmetric matrix's bytes packed and mirrored, a diagonal's bits, the values otherwise. `convert`
   to bool, `window_copy` and `gather_rows` of bools and a closure's lower half
   (`values::lower_bits`) read through it; Conversions.cpp's bit code is deleted. Then packing
   and the cast algebra: the map runs into a given class (`map::into`: the class and a triangle's
   `has_diagonal`, whatever the operand's class; `detail::convert_into` is the conversion into
   it; a diagonal result of another class reads its diagonal in bulk), and a copy into the
   operand's own dtype is the stored bytes where they are the values (`Reader::stored_bytes`;
   half precision no longer goes through single). So `pack_as` is a storage copy for the same
   class, the map of the identity into the class otherwise (bools through their bit words), and
   its per-class copy loops and generic fallback are deleted. A cast keeps a negated-pair or
   Hermitian class by the map's class rule (`unary_result`); an antisymmetric integer result
   holding the dtype's most negative value (it has no negative) is written out dense, found by
   one scan of its stored rows through the reader, so the dense detour of those casts and the
   packed-storage scans are deleted. `has_structure` and `causal_input_check` read through the
   reader in the dtype's compute type (dense storage in 64 x 64 tiles against their mirrors,
   other classes whole rows of the operand and of its transpose; bits whose values are 0 and 1
   as words). The class questions asked of an operand
   are one helper each: `values::bit_view` (Values.hpp) and `pattern::has_diagonal` (Pattern.hpp).
4. `+ - * /` onto zip (LinearAlgebra.cpp's element-wise entry and CpuElementwise*), then
   comparisons and bitwise. Done for `+ - * /` (ZipFamily.hpp, ZipArithmetic.cpp; CpuElementwise*
   deleted; storage-tier results written directly, no widened copy). Done for the six comparisons
   (ZipCompare.cpp: predicates with a bool result written as words; CompareKernels.hpp and its
   three units deleted; the compute dtype is the narrowest exact one, `resolve_compare`). Done for
   `& | ^ ~` (ZipBitwise.cpp; ~a is a ^ all ones; Bitwise.cpp's kernels and bit_counts deleted).
5. Reductions onto reduce. Done for `sum` and `min` / `max` of a matrix (ReduceFamily.hpp: one
   loop, the reduction an accumulator; a symmetric operand read over its upper half, a mirror
   counted twice or negated; a two-valued operand's counts from the order layer's count of its
   bits, its extremes done once each value it can take is seen; integers read as stored, the
   narrow unsigned ones too). The closure, cast-view, packed, dense and bit special paths of
   Reductions.cpp deleted. Then a vector's sum and NumPy's `sum(axis)` (`each_row`, `column_sums`;
   exact integer lines; the column sums of causal bits keep the bit kernels' product with ones);
   the axis-sum kernels and the dense vector sums deleted. Then the Frobenius / L2 norm
   (`frobenius_norm`, SquareSum: BLAS ddot blocks for double, SSE2 lanes for single, bytes exact);
   CpuSolver's norm paths and the closure norm deleted. Then `any` / `all` of the whole operand
   (`contains`, Seen: done at the first decisive value; every part stops once one is done), replacing
   the Python `sum(a != 0)`. Then (R2 B6 / B7) `prod`, `count_nonzero`, `var` / `std` (SqDev about
   the mean), `ptp`, `argmax` / `argmin` (the accumulator contract's positions) and the nan
   forms, whole and along each axis: `each_column<C, Acc>` takes any accumulator (lanes for the
   running sums, transposed tiles for the rest, bit blocks counted or scanned for their first
   bit) and replaced `column_sums`; the Python any / all composites and `axis=` TypeErrors
   deleted.
6. Delete what §4 lists (done for the normaliser and the per-operation structure rules of the zip entries:
   + - * /, comparisons and & | ^ take their class from a declared `BinaryAlgebra`,
   StructureResolver.hpp, and share one set of entry steps, ZipEntry.hpp); split what is left of LinearAlgebra.cpp by family (CODE_REVIEW Part B,
   mathA-2; done: Elementwise.cpp, VectorProducts.cpp, MatVec.cpp, LinearAlgebra.cpp for the
   matrix products, LinearAlgebraShared.hpp); rewrite Adding Operations.md around declarations (done: it describes the functor, the algebra, the
   entry and the family, the design as built; §3.3 amended to match).
7. Then the §1b family (`//`, `%`, `<<`, `>>`, `clip`, `round`, `cumsum`, `argmax`, `pc.where`
   with out-of-core index results), each a declaration on a family that exists.

The speed gate follows R2.md §4: the workloads of R1.md §3 (benchmarks/causal.py) must not get
slower, and no atlas cell more than 2x slower than today; the per-cell gate of R1 is not
reinstated.

## 7. Decisions for the maintainer

1. **Transcendental functions (exp, log, sin, ...): whose implementation.** (a) The platform's
   C library: fast, within 1-3 ulp of NumPy, but Linux and Windows can give different last bits.
   (b) One vendored implementation compiled into PyCauset (correctly rounded, CORE-MATH, MIT
   licence): the same bits on every machine and thread count, at or below 0.5 ulp from the true
   value, scalar code (likely slower than NumPy's SIMD on large dense float64).
   **Decided 2026-12-14: (a)**, gated at "within 4 ulp of NumPy".
2. **NumPy parity elsewhere (R2.md §3.2's open question).** With one reader, keeping NumPy's
   exact values and dtypes in every cell costs no extra code (the plain path computes in the
   same dtype NumPy does), so the recommendation is to keep full parity, and let only speed
   differ between fast and other cells.
3. **The Python-visible LinearOperator (R2.md §5).** Not part of this work: products already go
   through one route per question (BLAS, the bit kernels, the order layer). Recommended: decide
   it with the GPU question.
