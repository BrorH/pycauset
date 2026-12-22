# The scan family (design note, 2026-12-21)

**Status:** approved by the maintainer (Bror, 2026-12-21: "Let's put CumSum in R2"); built with
`cumsum`, `cumprod`, `nancumsum` and `nancumprod`. File: `src/math/ScanFamily.hpp`.

## The shape

A running value along each line, every prefix kept: `out[i, j] = f(out[i, j - 1], a[i, j])`
along axis 1, `out[i, j] = f(out[i - 1, j], a[i, j])` along axis 0, and along the C-order
flattening for `axis=None` (a vector of `rows * cols` values). The result has the operand's
shape; every element depends on all the elements before it on its line, in NumPy's order.

## Its users

| NumPy | step `f(r, x)` | start |
|---|---|---|
| `cumsum`, `np.add.accumulate` | `r + x` | 0 |
| `cumprod`, `np.multiply.accumulate` | `r * x` | 1 |
| `nancumsum` / `nancumprod` | `r + x`, `r * x`, a nan taken as the start value | 0 / 1 |
| `np.maximum.accumulate` / `np.minimum.accumulate` | `max(r, x)`, NaN kept | the first value |
| `np.logaddexp.accumulate`, a running `np.bitwise_or` / `and` | one functor each | |

The first four are built here; the rest are a functor each when they are wanted.

## Why no family can express it

- **map** computes each element from its own value: a scan's element needs every one before it.
- **reduce** keeps one value per line (or per call). Its parts are merged as a tree and only
  their totals survive; nothing writes an operand-sized result. A scan of length n has n
  results, and the carry from one part into the next is sequential (a float scan rounds
  differently if a part starts from a carry it did not compute itself).
- **zip** is two operands, element by element.

## The step contract

A step is a struct (the functor), written once over its running type `R`:

```cpp
struct Plus {
    template <typename R> static constexpr bool accepts = true;     // the running types it has a loop for
    template <typename R> R first(R x) const { return x; }           // the running value after the first element
    template <typename R> bool operator()(R& r, R x) const;          // r becomes the next running value; false on overflow
};
```

The family calls `first` on a line's first element, then the step once per further element, in
line order (a nan form's `first` maps nan to 0 or 1, the value its step skips to). Integers are exact: a step adds or
multiplies through the rulebook's checked arithmetic (`rules::Rules<R>::add_checked`,
`mul_checked`) and raises `OverflowError` where NumPy would wrap. Floats run in the compute type
and are rounded to the result dtype after every step (NumPy stores each prefix: a float16
`cumsum` is rounded to float16 at every element).

The family needs nothing else from a step:
- **Repeated values** (bits, a triangle's or a diagonal's structural zeros, a constant diagonal)
  are values like any other; a run of one value stops calling the step once it reaches a fixed
  point (`f(r, v)` has `r`'s bits: a sum over zeros, a product after a zero), so a triangle's
  zeros cost O(1) a run and a causal matrix's bits are turned into values a span at a time.
- **Mirrored halves** have no shortcut (every prefix is a result): the symmetric family is read
  by tiles in stored order (below).

## Dtypes

The result dtype is NumPy's (`promotion::resolve_accumulate`): bool and signed integers
accumulate in int64, unsigned ones in uint64, floats and complex keep theirs. `dtype=` names
another result dtype that the operand casts to safely (NumPy's `can_cast(..., "safe")`); others
raise `TypeError` for now. The running type is the result's integer type, or the compute type
of a float result (`compute_dtype_for`: float16 runs in float32, rounded each step). Value
bounds do not widen the result (NumPy's dtype is fixed before the values are seen, and the
values are written as they are made); they would only let a step skip its overflow test.

## The result class

Along a line, leading structural zeros map to the scan of zeros from the start value. When that
is 0 (`f(start, 0) = 0` and `f(0, 0) = 0`, checked once per call, so it holds for every step
above), the zeros stay structural:
- an upper triangle along axis 1 stays upper triangular (its diagonal or not);
- a diagonal along axis 1 is upper triangular with its diagonal (row i: zeros, then `d_i`
  repeated);
- along axis 0 the same holds for the transpose (a lower triangle stays lower; a diagonal is
  `scan(D, 1).T`).
Everything else is dense (`axis=None`: a vector). A symmetric operand is its own transpose, so its
axis 0 scan is `scan(S, 1).T`.

## Routes

- **axis 1:** rows in tiles, in parallel; each row read through the value reader (pieces:
  values, bits, a constant), scanned left to right, written through the sink. Whole rows read in
  bulk where the reader does (the symmetric family: its lower half by the access planner's
  mirror pieces, RawRows.hpp's `planned_rows`).
- **axis 0:** bands of rows in order; in a band the columns in spans, in parallel, each column's
  running value a lane, each row of the band then written. The band is read once (into a
  buffer of a few MB), so every reader is read in stored order and the sink's stripes complete
  band by band.
- **axis=None:** one line through the rows in order, scanned on one thread (as NumPy, so the
  rounding is NumPy's), with Ctrl-C checks between bands. Each band of rows is first read once,
  in parallel (the same band read as axis 0), and the scan runs over that buffer: a mirrored or
  bit operand's read is what costs, not the step.
- A transposed dense or triangular operand is scanned as stored along the other axis, the result
  transposed (`scan(A.T, k) = scan(A, 1 - k).T`).
- Long rows (a vector, a few rows) stay on one thread each: a scan's carry is sequential, and the
  values must not depend on the thread count.

## The rows of Adding Operations §1b

| System | The scan family |
|---|---|
| Memory plan | Allocates its result and per-band scratch only (a band of at most ~8 MB, n running values); no `core::Plan`. |
| Stored-order reads | axis 1 reads rows; axis 0 reads bands of rows; a transposed operand is read as stored; the symmetric family by tiles. The read gate covers it (`python -m tests.atlas.reads cumsum`). |
| Disk routes | Values are a function of the shape only (the line's order); the result is written through the families' sink (`io::Stored::rows`, `core::RangeWriter`), whole and once, so the explicit route is allowed. |
| Write sink | axis 1 writes rows in tile order; axis 0 writes each band's rows before the next band is read. |
| Grids | `block::tilewise` does not apply (a scan crosses leaves): a grid is read through the reader like any operand. |
| `out=` | The family takes a `core::Destination` where one is open (it reads each element before it writes it, at the same position). |
| Lazy operands | Read through the reader: a pending operand is realized by its read. |
| Kernel log | `scan.rows`, `scan.columns`, `scan.flat`. |
