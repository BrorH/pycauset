# The once-through loop (design note, 2026-12-29)

**Status:** approved by Bror, 29 December 2026. File: `src/math/StreamFamily.hpp`. Built with the running
sums and products (`cumsum`, `cumprod`, `nancumsum`, `nancumprod`), whose own loops it replaced; the reduce family
(every reduction of a matrix or of its lines) moved onto it next, then the zip family (element-wise maths of two or
three operands), then the map family (one operand): 4 of 4 families.

## The shape

Every element of an operand is read once, in order along its lines, and goes through a step into a
result. A line has a running value. Lines run along the rows, down the columns, or as one line through
all the rows in turn (`axis=None`).

map, zip and reduce are the same shape with parts switched off: map has no running value, zip has two
operands, reduce keeps the running value and writes no result. The families moved here one a pull request, each
deleting its own loops, so there is one place that knows how to walk a matrix.

## Its users

| NumPy | the step | when |
|---|---|---|
| `cumsum`, `cumprod`, `nancumsum`, `nancumprod` | `r + x`, `r * x`, a nan taken as 0 or 1 | built |
| `np.maximum.accumulate` / `minimum.accumulate`, `logaddexp.accumulate` | one step each | when wanted |
| `sum`, `max`, norms, `mean`, `any`, per line or whole | the accumulators of the reduce family | built |
| `A + B`, `A < B`, `where`, `clip`, exact 64-bit `+ - *` | the functors of the zip family (`stream::Each`) | built |
| `sqrt`, `isnan`, `A + 3`, `A ** 2`, `astype` | the functors of the map family (`stream::Each` of one operand) | built |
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

A step without a running value (`stream::elements`) gives one result for one value of each of its N operands:

| the step's | meaning |
|---|---|
| `Value`, `Result` | the type the operands are read in, the type stored |
| `value(v)`, `one(v)` | the result of one value of each operand; the same as it is stored |
| `span(x, len, o)` | `len` results; each operand is values or one value (`Args`) |
| `bits(x, len, w, b)` | a bool result's, into bits b on of the words w |
| `kMeasured` | a dense integer result's extremes are kept (the next integer operation needs no scan) |
| `kOnlyRead` | it may be asked only of values that occur together: it reports what it sees (an overflow) |
| `kSame` | one operand, and the result is the value read (a conversion): it is read into the result itself |
| `kScaled` | its span takes an operand under its real factor (`Args::scaled`), without a buffer |

`stream::Each` makes such a step of a functor, for one operand as for three. A functor's result may be of another type than
the one it computes in (`|z|`), and a double one is rounded to half precision once (`to_halves`).

The walk itself (`elements_of`) never sees the functor's type. `elements` hands it an `AnyStep`: the step's address and a
pointer to each of its functions, called once a span (a row, a block, a piece), never once a value; rows of a tile that lie at
equal distances (a turned operand's) go in one call (`rows`), whichever operation asks. The step lives on the caller's stack
for the call and the walk returns after its last part, so nothing keeps the address. The walk is `StreamWalks.hpp`, included
only by `StreamWalks*.cpp`, for the pairs of types listed there: a functor compiles its span loops and nothing else, and a
pair that is missing does not link (`PYCAUSET_HIDDEN`). A new compute type adds its lines there; a new functor adds none.

The walks of a running value keep the step as a template argument: the scans (`run`) and the reductions (`row_totals`,
`column_totals`, `total`). Their states are types of their own (a lane, a pair of sums, a place) that the walk holds in arrays, begins and
merges itself, so a form behind pointers needs another shape than `AnyStep`; it is not built. The reductions are compiled one
compute type a unit (`Reduce*.cpp`), the scans in `Scans.cpp`.

The step raises its own errors, so the operation's name is a field of the step. The call's plan and the trace
name are made by the operation's entry (`Scans.cpp`).

## Paths

A path depends on the storage and the direction alone.

- **Rows side by side in storage** are used where they lie, or converted a cache's worth at a time.
- **Bulk rows** (the symmetric family, transposed operands): bands of a page of each stored row, by mirror tiles. In RAM
  too where the walk writes a result row for each row it reads (`along_rows`): a matrix in memory can still be a mapped
  file or be pushed out by the system, and then each revisit of a page is a disk read (3-7 visits of a page in bands,
  23-43 in tiles of a cache's size: the read gate on one thread). A walk that keeps only running values (`row_totals`)
  reads whole rows in tiles of a cache's size in RAM: nothing it writes hides the read, and a band made int8 max along
  the rows of a 4,000 square 9.0 ms, not 0.6, on Windows. It visits each page more often; the read gate holds a budget
  for it. The first kind, with its result in memory, reads its band 128 columns at a time and keeps each row's
  running value from one to the next: the page visits of a band, and a buffer that stays in a cache (a band's whole rows
  are 32 MB at 8,000 float64). The columns right of the band, which the storage holds along the rows, are read where they lie.
- **Operands stored as the result is, all in memory,** go over the storage in one flat span (`map::flat_walk`); one read
  from a file sets up the stored-rows walk. To take back at step 3 (F7, the path table): asking each operand's read route
  and the loop's setup cost `&` of 32 x 32 bits about 200 instructions a call more than before the loop (dense) or 450
  (causal), of about 19,000 (`bit_words_small` in `benchmarks/db`).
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

For a step without a running value, in this order:

- **An identity or a diagonal result** is its n values. So is **a dense result of diagonals and constants**, over what f gives
  off the diagonal; where that is +0 and there is one operand, the storage is made as zeros (`zeros_beside_diagonal`) and only n values are written.
- **Rows of at most 64 values** (`kShortRow`) are gathered many at a time, a broadcast row or column spread beside them, and
  stepped as one span. A row at a time cost more than its values: a million bools in a column plus one value took 358 ms.
- **A bool result of bits or constants alone** is a function of 64 bits a time, over the whole matrix where every operand's words
  lie side by side, else over each row.
- **Values side by side in every operand and the result** are one span (`stream::flat_walk`).
- **A bool result of symmetric operands** is stepped above its diagonal and mirrored in 64 x 64 blocks of bits.
- **An operand read by mirror tiles** (a transposed one, the symmetric family) is walked in the planner's pieces of a band of rows:
  two operands meet in a block of each; one alone is stepped as the reader hands its runs over (`mirror_pieces`), and bits in
  memory by whole rows (`Reader::wide_pieces`).
- **A `kSame` step** gives the reader the result as its buffer: a row, a tile of whole rows, or a mirror piece of a dense result in
  memory. Values already of the result's dtype are copied as their stored bytes (float16 without a trip through single).
  A result of under 2 MB is made on one thread.
- **Rows that are one stored run each** (dense rows, a packed class's) are stepped at once: how they lie is asked once a call
  (`Lie`), and one operand's known zeros and constant diagonal beside the run are filled with f of them, asked once a task
  (`stored_row`). Asking piece by piece cost a 32 x 32 triangle's row 110 to 230 instructions.
- **Any other row** is cut where the nearest operand's piece ends (`cut_elements`), and each stretch stepped by what the pieces
  are: values, one value, or bits. Where no operand is values the step runs once for each combination of the bits.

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
"stream: mirrored lines", "stream: tiles of rows", "stream: pieces of rows"). A band is as many rows as
the plan grants, so it shrinks when memory is tight; the values do not depend on it. A shorter band of
bulk rows reads its stored pages again, so its claim asks for all of it as the least, and it shrinks only past 64 MB
(`access::kHeld`, the rule of `access::bands`). A file past the memory is read by the
stored-rows source (`values::walk_bands`), and results go through the one sink (`io::Stored`). Ctrl-C is
checked between bands: by the stored-rows source, by the pool's loops, and between the bands of a matrix in memory. The merged parts of one line through a file, and the parts of a dense file's rows when each row has its own answer, walk their rows by a cursor each (a dense file's
`PartRows`; a packed kind's or bits', `PackedRows`, two parts at a time with 32 MB pieces through a reader of their own): a band holds only two such parts, which would leave the
other threads idle. Every entry onto the loop declares what its walk holds of a file (`walk_bytes`; `band_walk_bytes` for a
walk of bands alone) as the plan's work.

## The running sums' own rules

- **Result dtype:** NumPy's (`promotion::resolve_accumulate`): int64 for bool and signed integers, uint64 for unsigned, floats and
  complex keep theirs. `dtype=` takes a safe cast only. Value bounds do not widen it.
- **Integers are exact:** a prefix that does not fit raises `OverflowError` where NumPy wraps.
- **Floats:** every prefix is rounded to the result dtype before the next step, as NumPy stores it (float16 runs in single precision).
- **`out=`** may be the operand itself.
- Mirrored rows and a flattened transpose read some pages more than once; their budgets are in `tests/atlas/reads.py`.

## The exact 64-bit integers

Of one operand (`checked_int64_scalar`: an integer plus or times a scalar past int64) the exact range is known before the call, so a result
that does not fit raises before any work, and the map runs modulo 2^64 in the result's type and class. Of two:

`+ - *` of integers whose bounds pass int64 run as one of two steps (`ZipArithmetic.cpp`): modulo 2^64 without a check where the
bounds fit the result's type, else in 128 bits, reporting a result that does not fit. Bounds that need a sign and pass
int64 fit neither type, so int64 is tried, then uint64, and only then `OverflowError` is raised. A result that may still raise is not
written into `out=`. The operands are read where they lie; no copy of them is made.

## What is not on the loop, and why

| routine | why | goes to |
|---|---|---|
| `kron` (`Kron.cpp`) | not once-through: b is read again for every row of a. It keeps its own walk | step 6, tiles and products |
| `make_rows` (`RawRows.hpp`, `Elementwise.cpp`) | it makes the rows of a pending `A + B` for a reader; it writes no result | the row source |
| a view over causal bits under `*` or `/` (`map::two_valued`) | it reads no value: the same bits with two other values, O(1) | stays |

`kron` against NumPy at about ten million results (milliseconds, float64 / int32 / bool; 4 threads): 60 x 60 with 50 x 50 takes 3.0 / 1.5 /
0.2 against 19 / 9.3 / 2.0. Its slow cases are bool columns, which it writes a bit at a time: 10,000 x 1 with 1,000 x 1 takes 46 against
1.4, 1,000 x 1 with 10,000 x 1 47 against 7.3, and 3,000 x 3,000 with 1 x 1 54 against 7.2. That is speed work for step 6.

## How the other families attach

Each is an option that a step declares. A step that does not declare it compiles to the loop without it.

| option | declared by | what changes |
|---|---|---|
| N operands | `Value` spans as an array (`Args`) | the row is cut where the nearest operand's piece ends (built) |
| bits as a result | `Result = bool` | the sink is `io::Bits` (built) |
| several results | a tuple as `Result` | one sink each |

Map is `elements` with N = 1. `MapFamily.hpp`, `ZipFamily.hpp` and `ReduceFamily.hpp` keep their entries and steps; none walks a
matrix.
