# The lines family (design note, 2026-12-22)

**Status:** proposed; waits for the maintainer's approval (Adding Operations §2, "No family
fits"). Planned file: `src/math/LinesFamily.hpp`, first users `sort` and `argsort` (R2 group B,
B15). Written by the NumPy-surface slot of the 22-24 December sprint.

## The shape

Each line of the operand in, one line out, where an output element depends on the **whole**
input line in an order the operation chooses (not a prefix, not a fold):
`out[i, :] = f(a[i, :])` along axis 1, `out[:, j] = f(a[:, j])` along axis 0, and the C-order
flattening for `axis=None` (one line of `rows * cols` values). The output line has a length the
operation fixes from the input length alone (the same, or k values: a median is 1, a
`partition`'s kth is the same length).

## Its users

| NumPy | per line | out length | out dtype |
|---|---|---|---|
| `sort` (`np.sort`, `M.sort()` in place) | the values in NumPy's order (nan last; complex lexicographic) | n | the operand's |
| `argsort` | the positions of that order, stable for `kind='stable'` | n | int64 |
| `partition` / `argpartition` | the kth value in place, smaller before, larger after | n | operand's / int64 |
| `median`, `percentile`, `quantile` along an axis (and `nan*`) | a selection and an interpolation | 1 (or q) | float |
| `np.unique` of one line, `np.searchsorted` of a sorted row | | | |

`sort` and `argsort` are built first; `median` / `percentile` are the next users worth having
(they are reductions to NumPy users, but a reduction's accumulator sees spans in pieces and
merges them, so a selection does not fit it).

`diff` is **not** a user: NumPy defines it as `a[..., 1:] - a[..., :-1]` (`!=` for bool), which is
the zip family's subtract on two windows of one operand, read in the same row tiles (the second
window's pages are the first's, already in memory). It is a Python composition of engine calls
(Adding Operations §1), and `n`, `prepend` and `append` are repeated calls and a `concatenate`.

## Why no family can express it

- **map** gives each element from its own value; a sorted element depends on the whole line.
- **reduce** keeps one accumulator a line and is handed spans in pieces, merged as a tree (parts
  fixed by the shape). A selection or an order needs the whole line at once, and its result is a
  line, not a value.
- **zip** is two operands, element by element.
- **scan** (`ScanFamily.hpp`, PR 332) carries one running value from front to back and writes
  each prefix; an order is not a prefix.

## The functor contract

```cpp
struct SortLine {
    static constexpr bool kPositions = false;                             // out: positions (int64) or values (C)
    static uint64_t out_len(uint64_t n);                                  // the output line's length
    static uint64_t scratch_words(uint64_t n);                            // per-task scratch, 64-bit words
    template <typename C, typename O>
    void operator()(C* line, uint64_t n, O* out, uint64_t* scratch) const;  // line may be reordered
};
```

(As built, `src/math/LinesFamily.hpp` and `src/math/Sort.cpp`, on a local branch until approval.)

- `line` is the logical line in the compute type `C`, contiguous, view applied (factor,
  conjugation, a transpose, a window: the value reader's `read_rows`, as every family). The
  functor may permute it in place (a sort is in place).
- `out` is the output line in its storage type `O` (C for sort, int64 for argsort); the family
  narrows half precision and packs bool the way the map family does, once a line.
- `Scratch` is per-thread pooled memory (`core::PoolScratch`), sized by a call the functor
  declares (argsort: n positions), so no allocation per line.
- Everything that differs by dtype is asked of the rulebook: NumPy's sort order is
  `rules::Rules<C>::sort_less` (nan last, complex lexicographic with nan parts last, npysort's
  `*_LT`), and its radix key `Rules<C>::sort_key` / `from_sort_key` (integers and real floats).
  No `if constexpr` on the type in a functor.
- Routes, one order: integers and real floats of a line of 64 or more take an LSD radix sort of
  8-bit digits (nan set apart to the end first; a digit every key shares skipped; stable, so
  argsort's ties keep their order), complex values and short lines `std::sort` /
  `std::stable_sort` with `sort_less`. argsort is always the stable order, whatever `kind`.
- Order is deterministic: the same output for any thread count (lines are independent; a
  stable sort's ties by position).

## How the family reads and writes

- **Rows (axis 1, and axis None):** tiles of whole rows read through `read_rows` in parallel,
  one line per task, written back in the result's row order. Front to back in storage.
- **Columns (axis 0), as built:** the rows of the operand's transposed view, read by
  `read_rows` (which reads a transpose by tiles in stored order), written as the rows of a
  result returned transposed. In memory this is 3-13x NumPy's speed (benchmarks/kernels.py
  `lines`). The disk-aware blocked route below is the plan for operands past the memory:
- **Columns (axis 0), planned past the memory:** a column block of width `w` is read as row windows `[j0, j0 + w)` of every
  row (each stored row read once per block), transposed in cache into `w` contiguous lines, and
  the `w` output lines transposed back into the result's rows. `w` is chosen so that a block's
  windows cover whole pages of every row (`w * sizeof(C) >= 4096` where the operand is past the
  memory) and `rows * w` values fit the plan's working memory (`budget::Claim`). Where they cannot
  both hold (more rows than the budget's pages), the family writes the transpose first (one
  sequential pass, storage on disk) and sorts its rows: two passes instead of one, declared in
  the memory plan and named in the kernel log (`lines.columns.transposed`), never chosen silently
  by a guess. Reads stay within the read gate's 1.5 per stored page.
- **Bits and structural zeros:** the reader hands them out as values (a sort cannot skip them:
  their positions move); a bool `sort` can count instead (`n - c` zeros, then `c` ones), which is
  the functor's `repeat`-style shortcut if it is ever wanted, not the family's.
- **Mirrored storage (the symmetric family):** read by its rows (`reads_by_tiles` where its
  logical rows would read stored columns), as the zip family does.
- **Result class:** dense. A sorted triangle is not a triangle; NumPy has no structure to keep.
  `M.sort()` in place writes into a plain dense operand only (`ensure_unique` with the whole
  storage); a structured class refuses with `TypeError` (its class cannot hold the result),
  as every in-place operation whose result leaves the class.
- **Grids:** `block::tilewise` does not apply (a line crosses blocks); a `BlockMatrix` is read
  through `read_rows` like any class.
- **Threads, Ctrl-C, progress:** lines on `ParallelBlocks` (work per line `n log n`), so a
  `10^4 x 10^4` sort stops within one tile.

## Speed as built (2048 x 2048, NumPy 2.5's np.sort / np.argsort(kind="stable"))

| | PyCauset, 4 threads vs NumPy | PyCauset, 1 thread vs NumPy |
|---|---|---|
| bool, int16 | 2-13x faster | 1.2-11x faster (argsort of bool rows 0.6x) |
| int64, float32, float64 rows | 1.3-3.6x faster | 0.46-0.9x (NumPy's vectorized sorts win) |
| int64, float32, float64 columns | 2.9-6.2x faster | 1.0-1.7x faster |
| complex128 | 2.6-3.3x faster | 0.8-1.1x |

Runs: 4 threads `benchmarks/db/Linux-x86_64-intel-xeon-2.10ghz-4c/20261222T020157Z` (the
first try, std::sort, 0.17-0.5x on int / float rows: `20261222T015929Z`); 1 thread
(`kernels.py --threads 1`) `benchmarks/db/Linux-x86_64-intel-xeon-2.80ghz-4c/20261222T023026Z`, another
machine. NumPy always sorts on one thread. A vectorized in-register sort for rows (as NumPy's
x86-simd-sort) is the next speedup, a faster route on the same family, if it is wanted.

## Out-of-scope for the first PR

`kind=` choices (every NumPy kind is accepted; all give the same values, argsort the stable
order), the blocked past-memory column route above, `M.sort()` in place, `order=` (structured dtypes: none
here), `np.lexsort`. `partition`, `median` and `percentile` follow in their own PRs on the same
family.

## Questions for the maintainer

1. Approve the family (name, file, contract above)?
2. `sort` of a causal matrix along an axis gives a dense bool matrix (each row's zeros then ones):
   fine, or should it refuse as a structure-losing operation on an order?
