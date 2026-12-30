# The once-through loop (design note, 2026-12-29)

**Status:** approved by Bror, 29 December 2026. File: `src/math/StreamFamily.hpp`. Built with the running
sums and products (`cumsum`, `cumprod`, `nancumsum`, `nancumprod`), whose own loops it replaced; the reduce family
(every reduction of a matrix or of its lines) moved onto it next, 2 of 4 families.

## The shape

Every element of an operand is read once, in order along its lines, and goes through a step into a
result. A line has a running value. Lines run along the rows, down the columns, or as one line through
all the rows in turn (`axis=None`).

map, zip and reduce are the same shape with parts switched off: map has no running value, zip has two
operands, reduce keeps the running value and writes no result. Map and zip still have their own loops over the
same storage. They move here one a pull request, each deleting its own loops, so there is one place that
knows how to walk a matrix.

## Its users

| NumPy | the step | when |
|---|---|---|
| `cumsum`, `cumprod`, `nancumsum`, `nancumprod` | `r + x`, `r * x`, a nan taken as 0 or 1 | built |
| `np.maximum.accumulate` / `minimum.accumulate`, `logaddexp.accumulate` | one step each | when wanted |
| `sum`, `max`, norms, `mean`, `any`, per line or whole | the accumulators of the reduce family | built |
| `A + B`, `A < B`, `where` | the functors of the zip family | next |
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

A step whose `Result` is `void` (a reduction) keeps each line's running value and stores nothing. Its `State` takes the
values itself (`values`, `scaled`, `repeat`) and declares how it uses them; what it does not declare is off:

| the state's | meaning |
|---|---|
| `merge(next)` | a line may be cut into parts, joined in order |
| `done()`, `covers(v)` | nothing can change it; the value v would not (a walk of bits stops once every value is in) |
| `kCounts` | it needs how often a value occurs, not only whether it does |
| `kPositions`, `at(k, step)` | it needs where each value is (argmax) |
| `kNegates`, `kConjugates`, `kMirrorBlind` | a value may stand for its mirror too (a symmetric kind's stored half) |
| `kExact` | the same answer however its spans are grouped (integers) |
| `Lane`, `lanes`, `absorb`, `join` | down the columns it takes a row at a time |
| `kLightLanes` | a value goes into its lane by one plain operation, about what reading it costs (sums, counts) |

The step raises its own errors, so the operation's name is a field of the step. The call's plan and the trace
name are made by the operation's entry (`Scans.cpp`).

## Paths

A path depends on the storage and the direction alone.

- **Rows side by side in storage** are used where they lie, or converted a cache's worth at a time.
- **Bulk rows** (the symmetric family, transposed operands): bands of a page of each stored row, by mirror tiles. In RAM
  too where the walk writes a result row for each row it reads (`along_rows`): a matrix in memory can still be a mapped
  file or be pushed out by the system, and then each revisit of a page is a disk read (3-7 visits of a page in bands, 23-43
  in tiles of a cache's size: the read gate on one thread). A walk that keeps only running values (`row_totals`) reads whole rows in tiles of a cache's
  size in RAM: nothing it writes hides the read, and a band made int8 max along the rows of a 4,000 square 9.0 ms, not
  0.6, on Windows. It visits each page more often; the read gate holds a budget for it.
  To take back once a walk can be told its operand is guaranteed in memory (F5): cache-sized tiles for the first kind
  too, where they were faster (cumsum along the rows of a symmetric matrix, Windows: float64 89 ms, not 120, and int8 79,
  not 92, at 8,000; but int32 22, not 18, at 4,000).
- **Short rows** of bits or of a window (at most 64 values): several rows gathered, then stepped.
- **Any other row** is cut into spans of values, bits and constants.
- **A row over 65,536 values**, along the rows or as one line, is read and written piece by piece; no whole row is held
  (bulk rows and columns do hold a band of whole rows).
- **One line and columns:** bands of at most 4 MB (more for bulk rows), read in parallel. One line is stepped on one thread, because a float
  sum's digits depend on the order. Columns are stepped in parallel, 256 a task.
- **One column** is one line.

For a step that merges:

- **One line** is cut into at most 64 parts of rows (`parts_of`), or 64 KB to 4 MB of values where they lie side by side, stepped in
  parallel and joined as a balanced tree. The cut is a function of the shape alone, so a float sum has the same digits
  whatever the thread count and wherever the operand lives.
- **Columns** are cut into blocks of rows by panels of columns (`column_parts`), in parallel: lanes, or 64 columns transposed at a
  time, or 64 x 64 bits at a time.
  Its inner loops are functions with plain arguments (`transpose_tile`, `count_columns`, `take_tile`, ...), not lambdas: a lambda
  the compiler keeps out of line reads each captured pointer again after every store.
  Rows made in memory (a triangle's) are made a panel of about 2^15 values at a time (`kPanel`), and a panel that is one
  constant (left of the diagonal) is one row that stands for all of them: whole rows were 2 MB a thread, and on 20 threads
  `prod` took 2.5 times as long as on 6. The panel does not change how a column's values are grouped. The blocks' running
  values lie in one pool block, not in a vector each (new pages every call on Windows).
- **A symmetric kind** is read by its stored half: each value and its mirror in one call (one line), or each stored row as
  a row's part and as a part of every column it crosses (`mirrored_totals`). In memory, lines along the rows are read this
  way for light lanes at every size, and for the rest from n = 6,144 (`kMirroredRows`): max and argmax were 1.3-2.5 times
  faster by whole rows at n = 2,048 and up to 1.4 times faster by the stored rows at 8,000 (float64, int32, 4 threads).
- **Bits** are counted by words (`picked`), a bit triangle's as a whole by the order layer.
- **A pending element-wise result** is stepped as its rows are made (`made_total`); nothing n x n is written.

**Sizes that fix the grouping of a float sum.** They are constants, not the plan's grant, because a float's digits depend on
them and may not follow the memory that is free:

| size | what it fixes |
|---|---|
| 64 KB to 4 MB (`flat_total`) | the parts of a whole matrix whose values lie side by side |
| 2^21 values, 8 to 256 rows (`kTileValues`) | the rows whose column parts are stepped together in a symmetric kind |
| 64 MB (`kStatesBytes`) | the most the blocks' running values take together, so how many blocks there are |

`tests/engine/test_reduce_placement_bits.py` pins the digits on both sides of the first two (16 MB, n = 8,192). The third starts to
matter past about 130,000 columns, too large for a test.

The result is a triangle along the rows of an upper triangle or a diagonal when the step keeps zeros; otherwise
dense. A transposed operand is walked as stored along the other axis and the result transposed (the entry does this).

## Memory and disk

The loop claims its scratch from the plan ("stream: tiles", "stream: bands", "stream: pieces", "stream: parts", "stream: columns",
"stream: mirrored lines"). A band is as many rows as
the plan grants, so it shrinks when memory is tight; the values do not depend on it. A shorter band of
bulk rows reads its stored pages again, so its claim asks for all of it as the least, and it shrinks only past 64 MB
(`access::kHeld`, the rule of `access::bands`). A file past the memory is read by the
stored-rows source (`values::walk_bands`), and results go through the one sink (`io::Stored`). Ctrl-C is
checked between bands. The merged parts of one line through a file, and the parts of a dense file's rows when each row has its own answer, walk their rows by a cursor each (a dense file's
`PartRows`; a packed kind's or bits', `PackedRows`, two parts at a time with 32 MB pieces through a reader of their own): a band holds only two such parts, which would leave the
other threads idle. Every entry onto the loop declares what its walk holds of a file (`walk_bytes`) as the plan's work.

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
| N operands | `Value` spans as an array | `cut_row` cuts where the nearest operand's piece ends; `walk_bands` already takes several |
| bits as a result | `Result = bool` | the sink is `io::Bits` |
| several results | a tuple as `Result` | one sink each |

Reduce attached this way: `cut_row`, `rows_block`, `each_tile` and the band walk serve steps with and without a result, and
`ReduceFamily.hpp` keeps the accumulators' entry and one adapter (`Transposed`). When the last family has moved, `MapFamily.hpp` and
`ZipFamily.hpp` keep only their steps.
