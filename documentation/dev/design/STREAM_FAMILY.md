# The once-through loop (design note, 2026-12-29)

**Status:** approved by Bror, 29 December 2026. File: `src/math/StreamFamily.hpp`. Built with the running
sums and products (`cumsum`, `cumprod`, `nancumsum`, `nancumprod`), whose own loops it replaces.

## The shape

Every element of an operand is read once, in order along its lines, and goes through a step into a
result. A line has a running value. Lines run along the rows, down the columns, or as one line through
all the rows in turn (`axis=None`).

map, zip and reduce are the same shape with parts switched off: map has no running value, zip has two
operands, reduce keeps the running value and writes no result. Today each has its own loops over the
same storage. They move here one a pull request, each deleting its own loops, so there is one place that
knows how to walk a matrix.

## Its users

| NumPy | the step | when |
|---|---|---|
| `cumsum`, `cumprod`, `nancumsum`, `nancumprod` | `r + x`, `r * x`, a nan taken as 0 or 1 | built |
| `np.maximum.accumulate` / `minimum.accumulate`, `logaddexp.accumulate` | one step each | when wanted |
| `sum`, `max`, norms, `mean`, `any`, per line or whole | the accumulators of the reduce family | next |
| `A + B`, `A < B`, `where` | the functors of the zip family | after reduce |
| `sqrt`, `abs`, `astype` | the functors of the map family | after zip |
| `vdot`, `divmod` | two operands into one value; one read into two results | last |

No existing family can carry the first two rows: map sees one element at a time, zip has no running value,
and reduce keeps only its totals.

## What the loop knows, and what the step says

The loop knows how the operand is stored and which way the lines run. It takes no argument that names
the operation. The step is a template argument and says how it uses values:

| the step's | meaning |
|---|---|
| `Value`, `Result`, `State` | the type read, the type stored, a line's running value |
| `begin()` | the running value before a line's first element |
| `span(state, x, len, o)` | the line's next `len` values |
| `repeat(state, v, count, o)` | one value `count` times (a triangle's zeros in O(1)) |
| `across(z, x, len, o, first)` | the next value of `len` lines (down the columns) |
| `zeros_stay(zero)` | whether leading zeros give zeros, so a triangle stays a triangle |

The step raises its own errors, so the operation's name is a field of the step. The call's plan and the trace
name are made by the operation's entry (`Scans.cpp`).

## Paths

A path depends on the storage and the direction alone.

- **Rows side by side in storage** are used where they lie, or converted a cache's worth at a time.
- **Bulk rows** (the symmetric family, transposed operands): bands of a page of each stored row, by mirror tiles.
- **Short rows** of bits or of a window (at most 64 values): several rows gathered, then stepped.
- **Any other row** is cut into spans of values, bits and constants.
- **A row over 65,536 values**, along the rows or as one line, is read and written piece by piece; no whole row is held
  (bulk rows and columns do hold a band of whole rows).
- **One line and columns:** bands of at most 4 MB (more for bulk rows), read in parallel. One line is stepped on one thread, because a float
  sum's digits depend on the order. Columns are stepped in parallel, 256 a task.
- **One column** is one line.

The result is a triangle along the rows of an upper triangle or a diagonal when the step keeps zeros; otherwise
dense. A transposed operand is walked as stored along the other axis and the result transposed (the entry does this).

## Memory and disk

The loop claims its scratch from the plan ("stream: tiles", "stream: bands", "stream: pieces"). A band is as many rows as
the plan grants, so it shrinks when memory is tight; the values do not depend on it. A shorter band of
bulk rows reads its stored pages again, so its claim asks for all of it as the least, and it shrinks only past 64 MB
(`access::kHeld`, the rule of `access::bands`). A file past the memory is read by the
stored-rows source (`values::walk_bands`), and results go through the one sink (`io::Stored`). Ctrl-C is
checked between bands.

## The running sums' own rules

- **Result dtype:** NumPy's (`promotion::resolve_accumulate`): int64 for bool and signed integers, uint64 for unsigned, floats and
  complex keep theirs. `dtype=` takes a safe cast only. Value bounds do not widen it.
- **Integers are exact:** a prefix that does not fit raises `OverflowError` where NumPy wraps.
- **Floats:** every prefix is rounded to the result dtype before the next step, as NumPy stores it (float16 runs in single precision).
- **`out=`** may be the operand itself.
- Mirrored rows and a flattened transpose read some pages more than once; their budgets are in `tests/atlas/reads.py`.

## How the other families attach

Each is an option that a step declares. A step that does not declare it compiles to the loop without it.

| option | declared by | what changes |
|---|---|---|
| no result | `Result = void` | the sink is left out and `o` with it |
| merged parts | `merge(State&, const State&)` | long lines may be split into parts fixed by the shape, joined in order |
| early stop | `done(const State&)` | asked between spans; stops the walk |
| N operands | `Value` spans as an array | `cut_row` cuts where the nearest operand's piece ends; `walk_bands` already takes several |
| bits as values | `picked(...)` | bits and constants reach the step without being written out |
| bits as a result | `Result = bool` | the sink is `io::Bits` |
| several results | a tuple as `Result` | one sink each |

`run`, `along_rows`, `one_line` and `columns` stay; reduce extends them and does not copy them. When the last family has
moved, `MapFamily.hpp`, `ZipFamily.hpp` and `ReduceFamily.hpp` keep only their steps.
