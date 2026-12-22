# Ctrl-C with a choice, and resume (design, for the maintainer's approval)

**Shelved (maintainer, 2026-12-19):** not built and not scheduled. Plain Ctrl-C stays as it is.
Kept for reference if the feature comes back.

R1.md §7 (maintainer, 2026-12-03 and 2026-12-06): "on Ctrl-C during a long computation, ask
whether to stop and discard, or stop and keep the work so that running the same script again
continues where it stopped (the finished chunks recorded with the file-backed result, keyed by
the inputs)", and resume after shutdown or power loss through the same machinery. R2.md §1
names it the first feature after R1. **Design only.** Nothing here is built until the operator
families are migrated and their old code deleted (the R2 rule: no new features before that).
Plain Ctrl-C (stop within a second, `KeyboardInterrupt`, temporaries deleted) stays as it is
until then, and stays the `discard` answer afterwards.

## 1. What exists (r2, 2026-12-15)

- **Ctrl-C** (`core/LongRun.hpp`, PR 61): `run_watched` runs a call's engine work on the calling
  thread; every 100 ms that thread polls Python's signals; Ctrl-C raises the operation's stop
  flag; loops stop between pieces (`ParallelFor`'s chunks, `throw_if_stopped`,
  `long_run_check_interrupt`) and throw `pycauset::interrupted`, which the bindings turn into the
  pending `KeyboardInterrupt`. Blocking LAPACK steps finish first (`run_step_watched`).
- **ParallelFor** (`core/ParallelUtils.cpp`): dynamic scheduling, chunks claimed in increasing
  order from one atomic counter, about 16 chunks per thread; the calling thread ticks
  `long_run_tick` between its chunks. So at any moment the finished items of a loop are
  `[start, next)` minus the chunks in flight.
- **Storage**: results are placed once, in RAM or in a nameless temporary file (the name removed
  as soon as it is mapped, so a killed process leaves nothing; Memory and Data.md). Write-behind
  passes already write a mapped result's dirty pages to disk while it is computed.
- **Container format**: two CRC-checked header slots, "room for append-only metadata updates
  committed by flipping a slot, which no code makes" (PyCauset Container Format.md);
  `payload_checksum` (64-bit) and `payload_uuid` in every saved file; a loaded snapshot is
  copy-on-write, so its payload never changes under its checksum.
- **Derived-value cache**: answers keyed on the exact view and invalidated on any write; records
  carry `derived_engine` (the build). The one place results may be cached (CLAUDE.md).
- **Determinism**: values do not depend on the machine's thread count or scheduling (R1). Resume
  relies on this: a region computed before Ctrl-C has the bytes an uninterrupted run writes.

## 2. Semantics

**At Ctrl-C.** The stop works exactly as today: the flag is raised, the workers leave at their
next piece, blocking steps end first. Once the engine has unwound to the bindings (GIL held,
workers idle), and only when the call is *resumable* (§4) and has run at least 10 s, the user
is asked:

```
pycauset: Ctrl-C. matrix product stopped at 41% (12 min 30 s spent).
  k  keep the work: the same call continues from 41% next time (12.3 GB in .pycauset/resume)
  d  discard it
Keep or discard? [k/D]
```

- `d`, Enter, a second Ctrl-C, or end of input: discard, as today.
- `k`: the record is committed (§3) and a one-line notice names it. Either way the call then
  raises `KeyboardInterrupt`, so the script stops as it does today; nothing returns a partial
  object to Python.
- Not resumable, or shorter than 10 s: no question, today's behaviour. A dense LAPACK call
  (`eigh` without `k`, `svd`, `qr`, ...) is one blocking step and is never resumable.
- Where nobody can answer (stdin not a terminal and not a notebook kernel), the policy decides
  without asking (§5). The question is Python code registered by the Python layer, as the poll
  and the progress line are today (`set_keep_decision`, beside `set_interrupt_poll`), so a
  notebook can answer it with its own input box; the engine knows nothing of Python.

**On the next run.** A call that finds a record for itself continues from it: only the missing
regions are computed, the record's file becomes the result's storage, and the record is consumed
when the call finishes (its name removed, as `set_temporary` does for any temporary). A notice
says so (`pycauset: continuing matrix product from 41%`). The result is bit-for-bit the result of
an uninterrupted run. A record that does not match (inputs changed, another engine build, a
different plan it cannot map, §3) is never used: the call starts from zero and says why once.

**After a crash or power loss.** Same as "keep", for calls that wrote checkpoints while they ran
(§3.3). The last checkpoint is what survives.

**What a record covers.** One interrupted call, and the finished inner calls of that same call
(the lazy `C @ C` a `save` was computing when its write was stopped). It does not cover earlier
statements of the script: a result the script computed and kept in a variable is the script's to
`pc.save`. That keeps the store a record of interrupted work, not a cache of results.

## 3. On-disk state

### 3.1 The record is a container file
`.pycauset/resume/<key16>.pycauset` (the spill directory's `resume/`): an ordinary
`.pycauset` container whose payload is the result's storage, laid out as the result would be
(dense rows, packed triangle, bit words), plus a `resume` namespace in its metadata:

| key | holds |
|---|---|
| `resume_op` | the operation's declared name and parameters, its result dtype / class / shape / view, `out`-free |
| `resume_inputs` | per operand: shape, dtype, class, view, and its fingerprint (§3.2) |
| `resume_engine` | the build (as `derived_engine`) |
| `resume_stage` | stage index of a multi-stage call, and the finished stages |
| `resume_done` | the finished regions of the current stage, as rectangles of the result in storage units (rows x word-aligned column spans), merged |
| `resume_state` | for an iterative solver: its checkpointed state, as `derived_objects`-style sections after the payload (§4) |
| `resume_spent` | seconds spent so far, for the progress line's estimate |

`<key16>` is a 64-bit hash of `resume_op`, `resume_inputs` and `resume_engine`; the full fields
are compared on lookup, the hash only names the file.

Regions, not chunk numbers: a chunk's size depends on the thread count (`range / (threads * 16)`),
so a record in chunks would not survive `set_num_threads` or another machine. A loop's items
declare the rectangle each writes (§4); a resumed loop skips an item whose rectangle is covered
and recomputes one that is partly covered (idempotent: the same bytes again).

### 3.2 Input fingerprints
- A loaded snapshot not written since: its `payload_uuid` and `payload_checksum`, read from
  memory: O(1).
- A lazy operand (closure, lazy product, factor view, later the coordinate causal matrix): the
  node's kind and parameters and its operands' fingerprints, recursively; never realized.
- Anything else: the 64-bit payload hash (`_payload_checksum`), one read of the operand. It is
  computed only when a record is written (at `k`, or the first checkpoint) or when a lookup
  matched every other field: never on a call that has nothing to resume.
- Storage `version` (the derived cache's) is recorded with it; a write to the operand during the
  call is already impossible (copy-on-write snapshot), so the fingerprint stays true for the call.

### 3.3 Commit protocol (keep and checkpoints)
A record never claims bytes that are not on disk:
1. take the finished set S (claimed minus in flight, §4);
2. write S's dirty pages to the file (`msync` / `FlushViewOfFile` under the write-behind's lock,
   as the explicit-read route does) and `fsync` it;
3. append a metadata block with S to the end of the file, `fsync`, then write the header slot
   with the next generation, `fsync`. The slot flip is the commit (the format's A/B slots,
   first user of "append-only metadata updates").

A torn step leaves the previous generation valid. Load picks the highest valid generation as it
does today.

- **File-backed result** (does not fit RAM): a resumable call estimated at 60 s or more
  (`WorkEstimate`) creates its result storage *named*, in `resume/`, from the start: naming a
  file costs nothing, and its pages go to that file anyway. Until the first commit the file
  holds no record, and the import sweep deletes it if its process is dead (the pid in the
  name, as for `.pycauset-tmp`). Checkpoints are written every 5 minutes on the watching thread
  (the calling thread's tick, never a worker), skipped when step 2 would take more than 1% of
  the time spent since the last one.
- **RAM result**: nothing on disk while it runs. `k` writes the finished regions to a new record
  file (one write of at most the result's size; refused with a message, and treated as `d`, when
  the disk lacks the space: checked before asking, so the question only offers what can work).
  Crash checkpoints for RAM results are opt-in (§5), because they write the result to disk once
  more.

## 4. How it plugs into the operator layer

No operation is special-cased. Resumability is a property of a **family's result loop**, declared
once per family, and the one entry `run(...)` (OPERATOR_LAYER.md §3.3) does the rest for every
operation on that family:

- `run` opens a `ResumeScope` (thread-local, like `OperationName`) when the call is long enough
  to watch and has no `out=` (a user's `out` matrix or an in-place `A += B` is the script's
  object, not a file we can keep). The scope holds the key fields (already computed by `run`:
  declaration, result dtype / pattern, operand descriptors) and, only if the store is non-empty
  and a lookup matches, the record to continue from.
- **Output-partitioned families** (map, zip, casts; products whose items each write their output
  tile in full: bit products by row block, the sprinkle's rows, closure write-outs) run their
  item loop through `ParallelForResult(items, region_of, body)`: `ParallelFor` plus the item's
  rectangle. With no `ResumeScope` it *is* `ParallelFor`. With one, covered items are skipped at
  claim time, and the finished set at a commit is `[start, next)` minus the in-flight chunks
  (each claimer stores its chunk's begin in a slot of the loop's shared state, one relaxed store
  per chunk; a chunk stopped by Ctrl-C adds itself to the in-flight list in its catch path).
- **Reduce**: its parts are already fixed (ReduceFamily.hpp: a fixed partition for bit-identical
  sums), so a part's accumulator is its record (`resume_state`), merged in part order on resume.
  Reductions are one pass; this is low priority.
- **Accumulating loops** (an item adds into an output another item also writes, as a k-blocked
  dense product that is not tiled by finished output): not resumable. They declare so, and Ctrl-C
  behaves as today. No fallback that pretends otherwise.
- **Iterative solvers** (block Krylov, Arnoldi): not a loop over the result. The solver exposes
  its state at restart boundaries (the basis, the projected matrix, the iteration and restart
  counts, the starting block's seed) as `save_state` / `load_state` on one interface,
  `Checkpointable`; commits happen only at a restart, so a resumed solve takes the same steps.
  The top-10 eigenvalues at n = 10^6 (31 passes, 12 minutes) is the workload this is for.
- **Multi-stage calls** (save of a lazy result, `eigvals_arnoldi`'s passes): each inner engine
  call with a result loop is a stage; the record holds the finished stages' outputs (they are
  its sections or, for a stage whose result is the next stage's input, its own record file
  referenced by key) and the current stage's regions. A stage whose output a later stage reads
  must write it into storage the record owns; the declaration says which.
- **Layers outside the families** (the order layer's walks, `longest_chain`, `layers`) declare
  their loops the same way when they are migrated; until then they are not resumable.

The rule for code: resumability comes from declaring the result loop, never from a check inside
an operation. `tools/check_dispatch.py` gets one more count: `ResumeScope` and record access
outside `core/Resume.*`, the families and `run` (baseline 0).

## 5. API (Python)

Only after the migration; listed here to settle the shape.
- `pc.set_interrupt(choice)`: `"ask"` (default where someone can answer), `"keep"`, `"discard"`
  (default where nobody can: a batch job keeps today's behaviour). Returns the setting it
  replaced, as `pc.set_progress` does.
- `pc.set_checkpoints(seconds)`: crash checkpoints for RAM results too (`None`: off, the
  default; file-backed results always checkpoint).
- `pc.resumable()`: the records in the store (operation, inputs' shapes, done fraction, size,
  age); `pc.discard_resumable(record=None)` deletes one or all. At import, one notice when the
  store is non-empty: `pycauset: 2 interrupted calls can be continued (14.1 GB; pc.resumable())`.

## 6. Cost

- **Nothing to resume, no Ctrl-C** (every ordinary call): one relaxed atomic load at the start of
  a watched call ("store empty") and, inside a `ResumeScope`, one relaxed store per chunk
  (about 16 chunks per thread per loop). No per-element work, no hash, no file name, no I/O.
- **Long file-backed result**: its file is named, and a checkpoint every 5 minutes, capped at 1%
  of the time (the dirty pages are mostly written by write-behind already).
- **At `k`**: one fingerprint read per non-snapshot operand and, for a RAM result, one write of
  the finished part. Paid only by the user who asked to keep.
- **Gate**: R2.md §4's workloads (benchmarks/causal.py, including bit-packed `C @ C`, the
  sprinkle and the bit matrix-vector passes) no slower with the feature on, measured with an
  empty store and with an unrelated record present.

## 7. Tests (when built)

- An interrupt at a chosen item (`_interrupt_after_items(k)`, test-only), `keep`, then the same
  call in a fresh process: equal bit for bit to an uninterrupted run, for every family x class
  (bits, packed triangles, dense) x a dtype per kind, and for a block Krylov solve.
- Kill (`SIGKILL`, `TerminateProcess`) after a checkpoint, resume, equal. Kill between steps 2
  and 3 of the commit: the previous generation is used.
- Changed input, another build, another thread count, `set_num_threads` between runs: a changed
  input or build starts from zero; a thread count does not matter.
- Discard and `pc.discard_resumable` leave nothing in `resume/`; a dead process's uncommitted file
  is swept at import.

## 8. Decisions for the maintainer

1. **Default when nobody can answer** (a batch job, a script piped to a log): `discard`
   (today's behaviour, no disk used) or `keep`. Recommended: `discard`; a batch job that wants
   to keep says `pc.set_interrupt("keep")`.
2. **A second named store beside the derived cache.** CLAUDE.md allows result caching only in
   DerivedCache.hpp. The resume store is not a cache (it holds interrupted work the user chose to
   keep, consumed when the call finishes, never answers a call that already finished), but it is
   a second place results live. Recommended: allow it as `core/Resume.hpp`, named in CLAUDE.md
   next to the derived cache, with the same invariant (an answer equals recomputation now).
3. **Crash checkpoints for RAM results**: opt-in (recommended: they write the result to disk once
   more) or on for calls estimated at an hour or more.
4. **Fingerprints of computed inputs**: a content hash (recommended: one read, paid only at keep
   or on a matching lookup) or provenance such as a sprinkle's (spacetime, n, seed), which is
   O(1) but not yet verified to give the same bits on every platform (R1.md §8).
