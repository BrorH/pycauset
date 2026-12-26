# A true plan: every byte the engine uses is a byte its plan knows

Status: the plan of record for the "make the plan true" goal (FINISH_R2_WEEK.md, "The meters
first"; Bror 2026-12-25/26). Steps 1-2 of §3 below are built; the rest is queued in order. Each
step is a shared fix: it closes one way a byte can escape the plan *for every routine*, and a gate
keeps it closed. A step is done only once the PC confirms it at real scale (§5).

## 1. The idea

The engine decides memory and disk in one place: the governing plan (MEMORY_PLAN.md). It picks
what stays in RAM and what streams, the slab and band sizes, and where each new storage goes. When
the plan knows every byte a call uses, that machinery already keeps the call inside the room: no
freeze, reads of the right size, the same on Linux and Windows. What goes wrong today goes wrong
because the plan is blind to some bytes. So the work is:

1. **Measure** how far the plan is from what each system sees (the meters, §2).
2. **Close every way a byte can exist without the plan knowing**, one shared mechanism per way,
   each moved onto by every routine that fits (§3).
3. **Gate** it: the meters become CI checks, so no new routine or change makes the plan wrong
   again (§4).
4. Only then **let the plan follow the machine during a call** (MEMORY_PLAN.md §10 steps 2-4: the
   lease, the moving margin). That is the long-term answer to freezes, and it needs true numbers.

## 2. The meters (built)

| Meter | What it compares | Where | Works for | Does not see (yet) |
|---|---|---|---|---|
| Memory account | each governing plan's claim against the process's private memory (Windows `PrivateUsage` and private working set, Linux anonymous resident), sampled every 5 ms | `Plan::last_account`, `_native._plan_account`; gate `tests/engine/test_memory_account.py`; `benchmarks/residency.py` (`account`) | every call that makes a governing plan | calls with no plan (§3.1); mapped file pages in the working set (§3.4) |
| I/O ledger | bytes the engine read and wrote per storage, explicit and through mappings, and each storage's read route | `IoLedger.hpp` (`mapped_read`, `mapped_written`, `routes`); `tests/engine/test_ledger_equals_device.py`; `residency.py` (`ledger`) | reads through the stored-rows source, the cursor and the value reader; writes reported to the write-behind | reads of the mapping by code that holds a read pointer and does not report (§3.2); writers that report nothing (the W-list) |

Measured on the PC (r2 e515f85e, 2026-12-26; GB; memory = plan peak / peak private commit / peak
working set; read = plan / device / ledger):

| Call | Memory | Read | Verdict |
|---|---|---|---|
| det 54k | 23.3 / 24.8 / 24.2 | 23.3 / 24.3 / 23.3 | true but for +1.5 commit (OpenBLAS, §3.3) |
| solve 54k | 23.3 / 24.8 / 24.8 | 23.3 / 23.5 / 23.3 | the same |
| cholesky 40k packed | 6.8 / 8.2 / 13.2 | 0 / 6.4 / 6.4 | operand read missing from the plan (§3.1); working set 2x (§3.4) |
| eigvalsh 40k k=4 | 6.4 / 1.5 / 6.6 | 6.4 / 6.4 / 0 | ledger blind (§3.2) |
| A @ A 30k | no plan | ? / 7.2 / 0 | no plan (§3.1), ledger blind (§3.2) |
| save_npy 54k | 23.3 / 1.3 / 20.0 | 23.3 / 23.3 / 23.3 | the .npy it writes is not in the plan (§3.5) |

## 3. The ways a byte escapes the plan, and the shared fix for each

### 3.1 A routine makes no plan, or an incomplete one
*Seen:* A @ A at 30k (no plan); cholesky (its operand's read not in its cost); the slab LU at low
room (its streamed factor read 2.4x, undeclared: a plan declares passes for operands only).
*Cause:* about 30 engine files each build their plan by hand from a cost they write.
*Fix:* the operator layer, which every call passes through, makes the plan from what the call
really gets and makes: its operands (from the arguments) and every storage it creates (each
placement takes a slot of the plan; the slot carries its predicted passes, which the ledger
holds the storage to). A routine's own cost only refines that plan (routes, passes, work).
*Gate:* a call that creates or reads 1 MiB or more with no governing plan fails (today only
under the I/O check: `Plan::place`'s "unplanned" breach).
*First piece (in the release PR):* a temporary's or result's slot declares its passes to the
ledger when its file is mapped (`io_ledger::declare_next`).
*Report when done:* every routine moved, and any left out with the reason.

### 3.2 Code reads the mapping without the ledger seeing it
*Seen:* eigvalsh (0 of 6.4 GB), A @ A (0 of 7.2 GB).
*Cause:* the ledger counts at the shared readers; code that holds a read pointer (BLAS on a mapped
operand, packed kernels) reads past them.
*Fix:* every read of storage already takes the read key (#816, `key::Read`). The point that
grants the key reports the range handed out, so any code that can read is counted; the grants
list gets a ratchet like the write key's.
*Gate:* `test_ledger_equals_device.py` over the scorecard's operations: ledger within 15% of the
device on Linux, the same column on the PC.

### 3.3 Memory that is not the engine's own
*Seen:* +1.5 GB commit on Windows on every BLAS-using plan (det, solve, inv).
*Cause:* OpenBLAS commits its per-thread buffers (about 23 MB a thread at the first level-3 call,
17 MB at the first factorization); `lapack_cost` counts 32 MiB in all.
*Fix:* the plan holds them as a standing claim of the commit room, sized from what was measured,
from the first BLAS-using plan on. Then `test_blas_buffers_are_in_the_account` turns strict on
Windows.

### 3.4 Mapped pages kept against the plan
*Seen:* the 54k inv held 13 GB of its operand's pages beside 15 GB private (available 0.6 GB, every
thread on page faults); cholesky's working set twice its plan.
*Cause:* when the plan marks an operand Streamed, nothing on the read path gives its pages back;
`Plan::keep` asked the machine's room instead of the plan's decision.
*Fix (in progress):* a Streamed storage keeps nothing (`Plan::keep`), and the shared value reader
lets go of what it has read, the pieces two behind while it reads and the rest when it finishes
(`StoredRows::reached` / `finished`), as the stored-rows walks already do. Every routine that reads
through the value reader gets it.
*Gate:* the PC's working set within the plan's peak plus the margin (residency.py's column).

### 3.5 Files a call writes outside the engine
*Seen:* save_npy at 54k writes 23.35 GB the plan does not know.
*Fix:* one store kind for "a file this call writes" (not an engine storage), declared by every
export through the shared writer, so its write-behind and room are planned.

## 4. The gates (what keeps the plan true)

- Memory: `measured <= claimed + max(64 MiB, 3%)` per plan, both CI systems
  (`test_memory_account.py`), and the PC scorecard's account column.
- Bytes: the I/O check (`PYCAUSET_IO_CHECK`): each storage read no more than its declared passes;
  the ledger against the device (`test_ledger_equals_device.py`).
- Coverage: no storage of 1 MiB or more without a plan (§3.1); no read key without the ledger
  (§3.2).

## 5. Done means

Each step is reported done only when the PC's scorecard shows it at real scale (54k dense, 40k
packed): plan, commit, working set, and plan, device, ledger within the gates' tolerances, for the
scorecard's operations (det, solve, inv, cholesky, eigvalsh, A @ A, save_npy), on r2.

## 6. Order

1. Meters (built: PR 888).
2. Streamed pages released and temporaries' passes declared (§3.4, first piece of §3.1).
3. The operator layer makes every plan (§3.1).
4. The ledger counts at the read key (§3.2).
5. The export store kind (§3.5).
6. OpenBLAS's commit held by the plan (§3.3; sized from the PC's numbers).
7. MEMORY_PLAN.md §10 steps 2-4: the plan follows the machine during a call.
