# Read once, write once: why disk traffic repeats, and the design that removes the cause

Status: study and design, 2026-12-24 (catalog 530, 553, 599, 600, 742, 851-854). The first
piece, the result placed where it ends up, is built (PR "save(C) writes the bits once").

## The question

Through the week, results were found written twice or three times (530, 553, 599, 600, 853) and
operands read 2-125 times (568, 851, 852, 854). Each was fixed where it was found, and the next
case had the same shape. Is there one cause?

## The answer

Yes, one cause, in three forms. **The shared layer (the plan, the writer, the destination)
answers questions, but asking it is optional, nothing records what a call actually read or
wrote, and so nothing compares the two.** Every routine decides on its own where its result goes
and how many times it reads its inputs. A routine that does not ask gets the default, which is
correct but costs an extra pass. In RAM that pass is a memory copy nobody sees. Past the memory it
is a full pass over the disk.

1. **Where a result goes is decided too late.** The routine that makes the result decides where
   its storage lives when it allocates it. The caller that knows where it ends (`save`, `out=`,
   `A += x`) finds out after the bytes are written. The only link between the two was
   `core::Destination`, and a routine used it only if it asked: 4 of about 130 places that make
   a result did. Anything else wrote to a temporary file, and the caller copied it. That is 530,
   553, 600 and 853 (`save(C)`: the causal bits were built into a temporary file of 62.5 GB, then
   copied into the save: 125 GB written, 62.5 GB read). About 30 kernels also write their results
   through raw pointers instead of the shared writer (`analysis/shared-layer-audit/io.md`, W1-W7),
   so on Windows their files get NTFS's zero fill (742): the same bytes written twice by the file
   system.
2. **How often an operand is read is decided in each loop, from its shape.** A multi-step routine
   (Krylov, the LU solve behind `inv`, the trace of a product) picks block sizes from constants,
   so its values do not depend on the memory. Then it runs its passes as separate calls, each
   opening its operand as "read once". The plan's `passes` figure is only used to rank routes and
   for a log line. Operands were never declared (`Cost::operands` was unset everywhere), and
   residency is all or nothing: a file a little bigger than the room left is "streamed", so every
   pass reads all of it from the device.
   - `eigvals_skew` of the Pauli-Jordan matrix at n = 10^6 read 7.8 TB in 4 h 13 min. The run's log
     puts 3 h 45 min in `require_skew`, an element-by-element check of a property the class already
     guarantees (PR 776), and about 28 min in the solve. How the 7.8 TB divides between the two is not
     measured. (An earlier version of this note gave the whole of it to about 125 block products: wrong.)
     The solve does stream the built bits once per product, because building them (by `save(C)`)
     drops the points' recipe (854; `MemoryMapper::take_produced`).
   - `inv` at n = 54,000: 85 blocks of 640 right-hand sides, each re-reading the whole factor (852).
   - `trace(A @ A)`: 5 reads of a file that is read once by design, Windows only, since PR 623's
     changes to the read routes (851; not pinned yet).
3. **Nothing measures it.** No check compares the bytes a call read and wrote with what its plan
   declared. The tests check routes ("goes through the sink") at sizes that fit in RAM, on Linux,
   where a re-read comes from the page cache and a second write is a memory copy. The read gate
   skips the linear algebra and the order layer. So 2x, 5x and 95x repeats pass every test and
   show up only on the PC, at full size.

## Is it a rewrite?

It is not a rewrite of the kernels. Their loops and values stay. It is a change of the contract
between a routine and the shared layer, in four parts. The fourth is new machinery:

| | Today | After |
|---|---|---|
| Result placement | a routine declares its result to its plan, which asks the destination, or gets a temporary file | the place where every new storage is made (`PersistentObject::initialize_storage`) gives a call's result its final home: no routine needs to ask (built) |
| Result writes | the shared writer, or raw pointers (about 30 kernels) | the shared writer only, ratcheted to zero by `tools/check_memory.py` |
| Operand reads | each loop decides its passes; operands undeclared | a call declares each operand and its passes; the plan answers with a group size (how many blocks share one read) and a resident share (how much of it stays in memory across passes) |
| Cheap forms | dropped when the bytes are built | kept beside the bytes while nothing writes them (the points' chart beside the causal bits) |
| Measurement | none | a per-call I/O ledger: bytes read per operand, bytes written, temporary files made, checked against the declaration |

### D1. Results placed where they end up (built)

A fresh destination (a save's payload section: new, zero, read by nothing) is taken where every
new storage is made. The first new storage of exactly its class, dtype, shape and size, made
outside a `Destination::Aside`, is the section's storage. `Aside` already marks the steps that are
not the result (operand copies, lazy operands computed inside a call). A product's `Aside`
keeps a fresh destination (`Aside::Keep::Fresh`), so every product route (triangular, path count,
diagonal) writes into it. A scratch of the result's exact class made before the result takes the
section first. Then the save sees another storage come back and writes the result over it, which
is correct but costs the old price. `tests/engine/test_written_once.py` sweeps every pending kind
through `save` and fails on any temporary file. On the old code it fails for the causal bits
(853) and for `C @ C`.

### D2. One writer

The audit's W-list moves onto `io::Stored` / `io::write_rows`, and `check_memory.py`'s raw-write
ratchet goes to zero for result storage. That removes the second path that lets the file system
write a result twice.

### D3. Declared passes, answered by the plan

This is the "Move multi-pass routines onto the plan" thread. A routine declares its operands with
their passes. The plan returns a group G, the blocks that share one read: for `inv`, G blocks of
right-hand sides per read of the factor, the way the LU's `slab_group` already works. Each block
keeps its own BLAS calls, so the values are identical. The plan also returns a resident share K,
the bytes of the operand that stay in memory across the call's passes, through `Plan::keep` for
the whole call. That replaces all-or-nothing residency. A Krylov solve declares about
`2 * basis / block` passes, so the plan can choose wider blocks, a resident share, or the points
route.

### D4. Keep the cheap form

This is the order layer thread. A built relation keeps its chart and lists in the storage's
derived-value cache (`LazyRecipe::realized`, dropped on a write). `relation_of` then returns the
bits together with the shortcuts, so `P @ v` after a save is the 0.1 s sweep again.

### D5. The ledger and its check (the part that stops this coming back)

- Every read through the stored-rows source and every write through the sink adds its bytes to the
  running call's ledger (`core::Plan` already travels into the pool's workers). The ledger also
  counts mapped first touches of a storage the plan declared streamed, and temporary files made
  (`MemoryMapper::files_created_bytes`).
- At the end of a call the ledger is compared with the declaration: reads ≤ (declared passes + a
  slack) × operand bytes, and writes ≤ result bytes + declared scratch. A breach is a test failure
  under `PYCAUSET_IO_CHECK=1` (the suites set it), and otherwise a debug-log line. It never changes
  a value or a route.
- The gate runs with the memory limit forced below the operand (`pc.set_memory_limit`), so even on
  Linux the routines take the explicit, streamed routes and every re-read is a counted read, not a
  page-cache hit. Multi-slab sizes stay small: the slab size is lowered for the gate, not the
  matrix size raised.
- The atlas read gate stops skipping `op.linalg` and the order layer.

### D6. New routines are covered without opting in (a requirement, not built)

- The engine counts at the call boundary, for every call. A routine that declares nothing gets the
  strict default: each operand read once, the result written once, no temporary file. More than that
  has to be declared, with its reason, where a reviewer sees it.
- Bytes that bypass the shared reader and writer (a raw `data()` pointer to a mapped file) are caught
  by comparing the ledger with the operating system's own count, and refused by a ratchet in CI.
- CI takes its list of operations from the public API, not from a list in a test. An operation with
  no measured case fails. (`tests/engine/test_written_once.py` is a list written by hand, so a new kind
  of pending result is not covered by it automatically.)
- Validation is a read like any other: no check repeats what the class guarantees, and one that does
  read is declared and counted.
- The gate is itself tested: a deliberate second read, second write and raw read must each fail it.

## Order

D1 (built), then D5, so every later change is measured. D3 and D4 are under way in their threads.
D2 is mechanical and can be done in parallel. 851 (trace on Windows) needs D5's ledger on the PC
to show which reader re-reads.
