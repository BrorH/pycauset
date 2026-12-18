# Protocol: Adding or Changing an Operation

**Status:** authoritative (R2 operator layer). PyCauset runs on the CPU only.

**Objective:** an operation that is correct for *every* dtype × structure × view × storage
combination by construction, as fast as NumPy or faster, and that adds no code per dtype or per
class. Most operations are a few lines: a functor and an entry function.

## 1. How an operation runs

```
Python function / operator             thin binding: no logic, no NumPy
        │
entry function                         src/math/*.cpp: one per operation
   result dtype   promotion::resolve*  (the NumPy rule, widened by value bounds for integers)
   result class   the family, from the operation's algebra (Pattern.hpp), or a structure rule
   compute dtype  promotion::compute_dtype_for
        │
a family                               src/math/{Map,Zip,Reduce}Family.hpp: one loop each
   reads every operand through the value reader (src/math/Values.hpp: every class, view,
   window, transpose, bit matrix), runs the operation's functor on the stored part of the
   result only, in parallel, with Ctrl-C and progress, in RAM or on disk
        │
the dtype rulebook                     include/pycauset/math/DtypeRules.hpp
   everything that differs by dtype (NaN tests, complex order, widening, wrapping arithmetic)
```

What you do **not** write: a loop per dtype, a branch per structure, view handling (factors,
conjugation, transposes, windows), bit-matrix handling, threading, Ctrl-C, out-of-core. The
family and the reader do all of it, once.

## 2. Which family?

Pick by the *shape of the computation*, not by the subject:

| The computation | Family | The operation is | Examples |
|---|---|---|---|
| one value in, one value out, per element (any parameters fixed for the call) | **map** (`MapFamily.hpp`) | a functor `f(x)` + its algebra | `exp`, `sqrt`, `abs`, `A + s`, `astype`, `A ** k`, a Taylor polynomial of order n |
| two operands, per element (NumPy broadcasting) | **zip** (`ZipFamily.hpp`) | a functor `f(x, y)` | `+ - * /`, `== < ...`, `& \| ^`, `maximum`, `hypot`, `arctan2` |
| many values to one (or one per row / column) | **reduce** (`ReduceFamily.hpp`) | an accumulator | `sum`, `min` / `max`, norms, `any` / `all`, `count_nonzero`, `mean` |
| matrix products, solves, factorisations, eigenproblems | linear-algebra routes (BLAS / LAPACK, the bit products) | a route in `LinearAlgebra.cpp`, `Decompositions.cpp` | `@`, `solve`, `eigvalsh`, `det` |
| a question about the causal order (relations, intervals, chains, links) | the order layer's families | a question on a family ([[internals/Order Layer|Order Layer]], "Extending it") | `C @ C` counts, interval sizes |

Nearly every NumPy function is in the first three rows. Things that look different usually
are not:
- **Extra arguments** (a base, an order n, a tolerance) are fields of the functor: `M ** k` is
  the map of `IntPow{k}` (ElementwiseMath.cpp). The family never sees them.
- **Different input and output dtypes** (`isnan` gives bool, `abs` of complex gives a real) are
  the functor's return type and the entry's result dtype.
- **A function of a matrix and a scalar** (`A + s`, `clip(A, lo, hi)`) is a map: the scalar is a
  field.

### No family fits

Some shapes have no family yet: running scans (`cumsum`), sorts, index results (`argmax`
with positions, `where`), gathers by data. For those:

1. **Stop.** Do not write a private loop or a new family for one operation.
2. Write a one-page design note in `documentation/dev/design/`: the shape of the computation, at
   least three NumPy operations that would use the family, why no existing family can express
   them, and its accumulator or functor contract.
3. The maintainer approves it. Then the family is added and its file name goes into
   `FAMILIES` in `tools/check_dispatch.py`. CI fails on any `src/math/*Family.hpp` not on that
   list.

A family is shared infrastructure for dozens of operations. "My operation is special" is
almost never a reason for one.

## 3. Adding a map operation, worked example

A hypothetical `pc.taylor_cos(M, n)`: the Taylor polynomial of cos of order n, element-wise.

**1. Semantics.** Result dtype as for `np.cos` (`promotion::resolve_float`: bool / int8 →
float16, int16 → float32, larger ints → float64, floats keep theirs). Values: the polynomial,
evaluated by Horner's rule.

**2. The functor** (next to its relatives, e.g. `src/math/ElementwiseMath.cpp`):

```cpp
// The Taylor polynomial of cos of order n: sum over k <= n / 2 of (-1)^k x^(2k) / (2k)!.
struct TaylorCos {
    int n;
    template <typename C>
    static constexpr bool accepts = std::is_floating_point_v<C> || values::is_complex_v<C>;
    template <typename C>
    C operator()(C x) const {
        const C x2 = x * x;
        C sum(1);
        for (int k = n / 2; k >= 1; --k) sum = C(1) - x2 / C((2 * k - 1) * (2 * k)) * sum;
        return sum;
    }
};
```

`accepts` lists the compute types it has a loop for. Anything a dtype changes beyond that
goes through the rulebook (`rules::Rules<C>`), never an `if constexpr` on the type (CI counts
those: `tools/check_dispatch.py`).

**3. Its algebra** (`pattern::Algebra`, Pattern.hpp): what it does to zero and to signs. This
picks the result's class for every structure, so state it exactly.
- `zero`: is f(0) = 0? Here f(0) = 1: **false**, so a triangle or diagonal gives a dense result.
- `parity`: 1 odd, 2 even, 0 neither. Here a polynomial in x²: **2**, so an antisymmetric
  matrix gives a symmetric one.
- `conj`: f(conj z) = conj f(z), and reals map to reals? Real coefficients: **true**, so a
  Hermitian matrix stays Hermitian.
- `branch_cut`: false (no cut).

**4. The entry function:**

```cpp
std::unique_ptr<MatrixBase> taylor_cos(const MatrixBase& a, int n) {
    if (n < 0) throw std::invalid_argument("taylor_cos: the order must be >= 0");
    const DataType result = promotion::resolve_float(a.get_data_type());
    const DataType compute = promotion::compute_dtype_for(result, a.get_data_type(), promotion::Compute::Math);
    return map::unary(a, pattern::Algebra{false, 2, true, false}, compute, result, TaylorCos{n}, "map.taylor_cos");
}
```

**5. The binding:** one `m.def` in `src/bindings/bind_math.cpp`, through `maybe_without_gil`
(bindings_common.hpp), and the Python function with its docstring.

**6. The atlas:** one `Op(...)` line in `tests/atlas/atlas.py` with the NumPy reference
(here a NumPy loop over the same polynomial). It runs every dtype × structure × view × storage
cell.

A function with **no parameters** that NumPy has (`np.sinc`, `np.log` in a new base) is less
still: a `MathFn` enum value, a row in `kFns` (its name, zero, parity, conj: the catalogue of
math functions), its `real_fn` / `complex_fn` case, and its name in `ufuncs.py`'s `FUNCTIONS`.
The entry, binding and dtype rule are shared.

### Zip and reduce operations

- **Zip:** a functor `f(x, y)` with `accepts` (ZipFamily.hpp's header), and `kPredicate` for a
  bool result (comparisons: ZipCompare.cpp), and its algebra (`structure::BinaryAlgebra`,
  StructureResolver.hpp): is f(0, 0) = 0, does a zero operand give 0, does f commute or
  anticommute, what does it do to signs and conjugates. The entry resolves the result dtype with
  `promotion::resolve`, then takes ZipEntry.hpp's steps: `runs_transposed` (the orientation
  rule), `result_class` (the class from the algebra) and `run` (the result created, the family
  run). `Bitwise.cpp` is the shortest pattern.
- **Reduce:** an accumulator (the contract is in ReduceFamily.hpp's header: `values`,
  `repeat`, `merge`, ...). The family hands it spans of values, counts of a repeated value
  (bits, structural zeros: an O(n²/64) sum of a causal matrix) and mirrored halves.
  `Reductions.cpp`'s `SumOf` / `ExtremesOf` are the pattern. Exact integer sums; float sums in
  fixed parts merged in order, so results do not depend on the thread count.

## 4. Dtypes

The result dtype comes from `promotion::resolve*` (core/PromotionResolver): NumPy's rule, with
PyCauset's documented differences ([[internals/DType System|DType System]]: bit counting,
integer results widened by value bounds instead of wrapping). A new rule goes there, not in
the operation.

The compute dtype comes from `promotion::compute_dtype_for`: float16 computes in float32, as
NumPy does, and an integer result that fits uint8/16/32 computes in it. A functor is written once
over its compute type C. Anything that differs by type (is it complex? its real part type? NaN?
an order for complex numbers? a wider accumulator?) is asked of `rules::Rules<C>`.

## 5. Structure rules

The class comes from the operation's algebra (map: `pattern::Algebra`; zip:
`structure::BinaryAlgebra`), never from a rule written for one operation. A structure
rule beyond that exists only when the *result* has a structure the algebra does not give
(triangular @ triangular is triangular), or when the structure changes the cost (diagonal @
diagonal is O(n)). Each rule covers every dtype, states when it applies (no window, square) and
otherwise falls through, and states any deviation from NumPy (skipping structural zeros differs
only where `0 * inf` would be nan). The structure comes from the operand's **class**, never from
a flag.

## 6. The gates (all must pass before the merge)

| Gate | Command | Requirement |
|---|---|---|
| Correctness | `pytest tests/atlas` | 0 ✗ cells, no regression against `documentation/dev/atlas/atlas.json.gz` |
| Speed | `python tools/speed_gate.py BASE_PYTHONPATH NEW_PYTHONPATH` (instructions per call under callgrind, single thread, repeatable to 0.01%; add the changed operation's cases to its list, bit matrices included); interleaved wall-clock timing for threaded and memory-bound cases; the NumPy ratio | no case above 1.02x of r2, none slower than NumPy; anything called noise goes on the re-check list; the runs are committed to `benchmarks/db/` with the PR (BENCHMARKS.md, "The database") |
| Suites | `pytest` (engine, blockmatrix) and `PYCAUSET_LAZY=0 pytest tests/engine` | pass |
| Dispatch | `python tools/check_dispatch.py` (CI) | no new dtype switch, class question (`dynamic_cast`, `cls::as`), type branch or family |
| Regressions | `tests/engine/test_regress_<subject>.py` | a test per bug fixed |

## 7. Forbidden

- NumPy as a backend. NumPy is the oracle.
- Silent fallbacks (`try { fast } catch { slow }`). Errors surface.
- A loop per dtype or per class where a functor in a family works; a new family for one operation.
- `if constexpr` on a type outside the rulebook, the reader and dtype dispatch (CI counts them).
- `dynamic_cast`: a class question is asked through `core/ClassQuestions.hpp`, by the class's
  tag (structure, dtype, bit view), and a question a ladder of casts keeps asking gets a name there.
- A private copy of the view rule (`include/pycauset/math/ViewValue.hpp` is the one).
- `get_element_as_*` loops in kernels: read through the value reader or `read_rows`.
- Caching results outside the derived-value cache (`math/DerivedCache.hpp`); guesses
  (sampling, heuristics) deciding a value. Only the order layer's planner chooses a route by
  cost, because every route there gives the same answer.
- A loop or BLAS call that Ctrl-C cannot stop: loops run through `ParallelFor` (the families
  do), a BLAS call that can pass ~1 s goes in panels, a single LAPACK call through
  `cpu::blocking` (WorkEstimate.hpp).
- `warnings.warn(..., stacklevel=N)` in Python: use `_internal/warnings.warn(message, category)`.

## 8. Shared tools

| Need | Tool | Where |
|---|---|---|
| Read any operand's values in a compute type (every class, view, window, bits) | `values::Reader<C>` | `src/math/Values.hpp` |
| Logical rows / the diagonal of any matrix into a buffer of any compute type | `read_rows`, `read_diagonal` | `math/ViewRead.hpp` |
| The value of one element through its view | `view_value(raw, factor, conj)` | `math/ViewValue.hpp` |
| An operand as plain dense of a dtype; the same with the view folded in | `convert(a, dtype)`, `write_out(a)` | `math/ScalarOps.hpp` |
| Dtype conversion keeping the class | `convert(a, dtype, Keep::Structure)` | `math/ScalarOps.hpp` |
| Value bounds of an integer operand; the dtype a range needs; the range a dtype holds | `int_range`, `bounded_int_dtype`, `dtype_range` | `math/ValueBounds.hpp` |
| What the rulebook says of a dtype held at run time (never a `switch (DataType)` of one's own): part widths, the integer dtype of a width, the float dtype holding an integer dtype, a storage-tier dtype's compute dtype, a scalar rounded as a dtype holds it | `rules::float_part_bits`, `int_bits`, `int_dtype`, `float_dtype`, `float_bits_holding`, `compute_dtype`, `held_as` | `math/DtypeRules.hpp` |
| NumPy's LAPACK dtype | `lapack_dtype(a, b)` | `math/LinearAlgebra.hpp` |
| Typed traversal of any class | `visit_matrix(m, f)` / `visit_dtype` | `core/DTypeDispatch.hpp` |
| Which class an operand is (never `dynamic_cast`): `cls::as<C>(m)` (a question, counted), `cls::expect<C>(m)` (the class the caller made or dispatched on; throws otherwise), and the named questions `bit_view`, `closure`, `lazy_closure`, `causal` (a causal matrix as the order layer reads it), `view_bits`, `plain_bits`, `stored_diagonal`, `data<T>`; `cls::with_view<V>(m, f)`: a view over bits as its typed class, whatever its cell type | `cls::` | `core/ClassQuestions.hpp` |
| A kernel that exists for a few dtypes only: `visit_dtype_in<Ts...>(dtype, f)` (whether `dtype` is one of them) | `visit_dtype_in` | `core/DTypeDispatch.hpp` |
| A vector as a 1 × n matrix | `as_row_matrix(v)` | `math/VectorOps.hpp` |
| Gathers, scatters, masks, index results (nonzero, argwhere, A[mask]) | `gather_rows`, `gather_dense`, `scatter_dense`, `index_positions` | `math/Gather.hpp` |
| Bit helpers (64 bits at an offset, bytes from bits, 64 × 64 transposes) | `bits64_at`, `unpack_bits`, `transpose_bits64`, ... | `math/RawRows.hpp` |
| Scheduling a copy loop | `ParallelBlocks(n, work_per_item, f)` | `core/ParallelUtils.hpp` |

## 9. Performance notes

- A vector is one long row: the families split long rows into spans. A hand-written loop must
  too.
- Read operands where they are, through the reader; an operand-sized copy pays its page faults
  (8 MB: ~3 ms).
- Scratch buffers of a tile are `core::PoolScratch<T>` (the Windows heap returns pages of freed
  blocks of 128 KiB and more).
- An operand-sized work buffer is storage (a temporary matrix), so it is placed in RAM or on
  disk like any object ([[internals/Out of Core.md|Out of Core]]).

## Definition of done

- [ ] Semantics written down (the NumPy reference; any deviation documented).
- [ ] The family chosen by §2; a functor or accumulator, its algebra stated.
- [ ] Atlas entry; `pytest tests/atlas` passes.
- [ ] Benchmarks in the PR: no case slower than r2 or NumPy, bit matrices included.
- [ ] Suites pass in both lazy modes; `check_dispatch` passes.
- [ ] Docstring, then `python tools/gen_api_docs.py`; `CHANGELOG.md`; a new binding: `python tools/gen_stub.py`.

## See also

- `documentation/dev/design/OPERATOR_LAYER.md`: the design of the reader, the families and the rulebook
- [[project/protocols/Adding Types|Adding Types]]: new structures and dtypes
- [[internals/Order Layer|Order Layer]]: causal-set code
- [[internals/DType System|DType System]]: promotion, overflow, bit rules
