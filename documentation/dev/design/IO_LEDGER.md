# The I/O ledger: measured reads and writes against the declared ones (ONE_PASS.md D5/D6)

Status: built 2026-12-24 (branch `claude/project-thread-1gzgpe`). There is one mechanism for
comparing what a call declared with what it actually read and wrote. "Move multi-pass routines
onto the plan" (PR 775) and "Audit routines bypassing shared layers" agreed to it.

## What it counts

`include/pycauset/core/IoLedger.hpp` keeps four counts per storage, keyed by the first byte of
its data:

| count | where it is counted |
|---|---|
| read | explicit reads: `StoredRows::Cursor::start` (pread / ReadFile, as issued) and `RangeWriter::read` |
| put | `RangeWriter::put`: bytes handed to the shared writer, on either route |
| written | `RangeWriter::write`: explicit writes to the file |
| created | `MemoryMapper` constructor: a new file's size |

Reads through a mapping are page faults, which the ledger cannot count. The read gate counts them
(`core/ReadGate.hpp`). It now also gates a file's mapping and reports its faults per operand.
`pycauset._ledger.measure(fn, **operands)` adds the two. Under `_ledger.squeeze()` the conditions
are the atlas's past-memory ones: every object is a file, there is no room, and explicit routes
are forced. The result is what the call would read and write past the memory, measured on a
small machine.

The ledger is off by default, at one relaxed load per explicit read or put. It is on while a
window is open, and for the whole process under `PYCAUSET_IO_CHECK=1`. With the check on:

- every plan that declared operands (`Cost::operands`) is checked when it ends. An operand read
  more than (passes + 1) times its bytes is a breach;
- storage of 1 MiB or more placed inside an operation with no governing plan (not
  `Plan::Outside`) is a breach. This is the run-time half of "no result without a plan", as
  "Audit routines bypassing shared layers" asked.

Breaches are collected (`_ledger.breaches()`) and written to the kernel log. They never change a
value or a route. `core::OperationName` records every outermost operation entered while the
ledger is on (`_io_ledger_seen`). That record is the basis of the coverage check (below).

## The gates

- `tests/atlas/io_column.py` runs every atlas cell (op x dtype x structure x view) on files past
  the memory, with the ledger. It holds each cell to one read per operand, every file made
  written once and through the writer, no temporary, and reads through the stored-rows source.
  `DECLARED` (more passes or temporaries, each with a reason) and the snapshot
  `documentation/dev/atlas/io.json.gz` (today's problems, readable in `IO.md`; it may only shrink)
  are the one place for the test side. CI runs the column on every PR in four shards, fails on a
  problem the snapshot does not hold or that grew, and fails when the PR's snapshot holds more
  problems than its base branch's (`--ratchet`). The operator registry that "Audit
  routines bypassing shared layers" is building will replace `DECLARED`.
- `tools/io_ledger_sweep.py` covers the routines the atlas does not: top-k, save and load, and the
  causal sets.

## First measurements (r2 f66d6d6a, Linux, 4 threads; float64 column)

2,788 cells ran, and 2,003 of them break the contract:

- **1,974 cells (227 ops) read their operands through the mapping**, even with the explicit
  route forced. Most families walk the stored rows on the mapped route, and only the pull form
  and a few routines take the call's read route. On Windows that is the slow route, and it is the
  route where re-reads stay hidden in the page cache on Linux.
- **219 cells (49 ops) read an operand more than once**, up to 8.7x: `var` / `std` / `prod` /
  `norm3` along an axis 8.2-8.4x, `pack_as_*` of a transposed triangle 8.7x, `tensordot_crossed`
  5.9x, `cumsum` / `flip` / `triu` / `reshape`. The read gate over RAM storage (reads.py) does not
  see most of these, because a file past the memory takes other routes.
- **65 cells (7 ops) write their result past the shared writer**: `argwhere`, `nonzero`,
  `flatnonzero`, `where1`, `mask_getitem`, `astype_bool`, `imag`. The sweep adds `A @ B`.
- 3 ops make a temporary file: `mask_getitem`, `save_load`, `tensordot_crossed`.

The sweep (n = 2,000, causal n = 20,000) adds these. `trace(A @ A)` reads A 5.2x on Linux, so 851
is not Windows-only. Its blocks' `A * A.T` alone reads 6.4x, and on Windows every read is from
the device. `eigvals_skew` reads its operand about 125 times at any size: Krylov products with
nothing resident. `save(C)` builds C in a temporary file first, until PR 771 merges.
Data: `/mnt/project-files/analysis/one-pass/io-column-float64.json`, `sweep-r2-f66d6d6a.json`.

## What this says about the cause

The contract in ONE_PASS.md (a routine declares, the plan answers, the ledger checks) is
necessary but not enough. The measurements show a second structural gap: **the shared read layer
exists, but most kernels can still reach the mapped bytes without it.** The stored-rows source
decides the read route only for walks that ask it. So:

1. One read route per call, without exceptions. The push form of `StoredRows` takes the call's
   route as the pull form does, so every family reads through it. That makes the read side as
   single as the write side will be after D2.
2. Raw storage access needs a capability: the audit thread's `key::RawStorage`. A kernel cannot
   read or write mapped bytes except through the source or the sink.
3. The ledger gate fails CI on any cell outside `DECLARED` and the snapshot. Together with the
   operation names `OperationName` records, it fails on any public operation that no measured
   case reaches.

## The call boundary (every public call, on in the test suites)

`core::OperationName`, outermost, is the call boundary: every public function and causal-set
method (python/pycauset/_internal/operation_names.py) and every operator (named in the bindings)
has one, so an operation added later is covered without opting in. Under the check
(`PYCAUSET_IO_CHECK`, on in `tests/conftest.py` for every suite; `=0` turns it off) each call is
a ledger window, and when it ends every storage it touched is held to the strict default:

- read at most (passes + 0.15) x its bytes, passes 1 unless a plan of the call declared more for
  it (`Cost::operands`; `io_ledger::declare`): the call's outermost plans one after another add
  up (a structure check's pass, then a solver's sixteen), a nested plan's passes are within its
  outer plan's (`io_ledger::plan_begin`);
- a file it made written at most 1.15 x its size through the shared writer;
- a file of 1 MiB or more it made with nothing put through the writer: a raw write.

A breach fails the test that caused it (the `_io_check` fixture), named. The boundary sees
explicit reads only: a read through the mapping is a page fault no counter sees outside the read
gate, which is why the reads move onto one path (ONE_READ_PATH.md) and the I/O column runs every
cell under the gate meanwhile.

## The gates are tested

`tests/engine/test_io_gate.py` plants four violations (`_debug_io_plant`: a double read through
the stored-rows source, a read past it through the mapping, a double write, a raw write) and
requires each to be flagged by the boundary (all but the mapped read) and by the column's judge.

## Not done yet

- The coverage check: every public operation in `_io_ledger_seen` after the column and the sweep,
  or exempt with a reason.
- The swap from PR 775: its 16 cases and 12 KNOWN entries move here, and
  `read_gate::declare` / `Counts::declared` are deleted.
- Splitting the 7.8 TB between `require_skew` (`has_exact_structure` without `by_class`, element
  by element) and the solve. This needs the ledger on the PC.
