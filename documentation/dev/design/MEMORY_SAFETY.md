# Memory safety: the machine stays usable (R1)

**Decision (maintainer, 2026-12-07 night):** PyCauset itself keeps the machine usable while it
works on data larger than RAM; no external tool may be what makes a run safe ("the end user won't
be running it through that watchdog"). The headroom is not a fixed number of gigabytes: it adapts
to the machine and to what else runs on it. In R1: R1 already promises it (`set_memory_reserve`:
"the machine slows to the disk's speed instead of freezing"), and the measurements below show the
promise does not hold on a machine in use. A fix of the headline feature, not new scope.

## 1. What happened (Windows, 10 cores, 32 GB, NVMe; the maintainer using the machine)

- **The crash (catalog 293, fixed):** `(2 * C) @ x`, n = 200,000, int64 values near 2^40: the
  product wrote the scaled causal matrix out as a dense integer matrix (~320 GB); RAM and C: hit
  100%, Windows froze and restarted. Fixed by a route over the bits, and guarded by
  a bound on a matrix-vector product's own storage (its operands' size or the free memory,
  whichever is larger; past it MemoryError before allocating; now the plan's storage bound,
  core/MemoryPlan.hpp).
- **The 2,000,000-element sprinkle** (`benchmarks/out_of_core.py --n 2000000`, a 250 GB file),
  three attempts, each stopped during the sprinkle by an external watchdog:
  - default reserve (10% of RAM, at most 2 GiB): the process's working set 21.6 GB, the machine's
    available memory 2.0 GB after 6.5 min;
  - reserve 8 GiB: available 12 -> 2.9 -> 2.0 GB within ~5 min (the reserve did not hold);
  - reserve 8 GiB and **no resident part** (`_set_io_hints(True, True, False)`): unwritten
    (modified) pages stayed at 0.3-0.5 GB throughout; available memory plateaued at 3.1-3.5 GB,
    held by clean mapped pages in the process's working set (reclaimable, already on disk).
- **A killed run holds its memory for minutes**: Windows writes a killed process's unwritten
  mapped pages to the (deleted) file before releasing them (the same mechanism as catalog 261).
- **Round 22 (catalog 294-295):** `C @ v` with int64 values whose sums overflow builds a dense
  temporary of 40-56 bytes per element before raising OverflowError (n = 20,011: past 6 GB).

## 2. The principle

Never take the last free memory of the machine, and adapt continuously:

1. **The operating system says when memory is tight**, not a fixed threshold of ours.
2. **Only memory that is hard to give back counts**: PyCauset's private allocations (RAM-backed
   objects, the buffer pool, scratch), its unwritten (dirty) mapped pages, and pages it keeps
   resident on purpose. Clean mapped pages are the OS's to reclaim at once; they are not "used".
3. **Unwritten data stays small**: at most a second or two of the disk's write speed in flight,
   checked in small steps.
4. **Under pressure PyCauset gives memory back** (resident parts, pool) and **pauses its writers**
   for as long as it is the one growing; it does not give up after a fixed time.
5. **An operation refuses a temporary the machine cannot hold** (the plan's storage bound, core/MemoryPlan.hpp).

## 3. Mechanisms, and where they go

### 3.1 A pressure signal (core/MemoryGovernor)
One query, `pressure()` -> none / rising / high, from the OS's own measure:
- **Linux:** PSI, `/proc/pressure/memory` (`some avg10`, `full avg10`); inside a cgroup v2 its
  `memory.pressure`, and `memory.current` against `memory.max` (MemoryGovernor already reads the
  cgroup limits); `MemAvailable`, `Dirty`, `Writeback` from `/proc/meminfo`. Kernels without PSI:
  MemAvailable against a floor derived from total RAM (documented fallback).
- **Windows:** `CreateMemoryResourceNotification(LowMemoryResourceNotification)` and
  `QueryMemoryResourceNotification` (the OS's own low-memory threshold, set from the machine's
  RAM), `GlobalMemoryStatusEx`, and the modified (unwritten) page list (PDH counter `\Memory\
  Modified Page List Bytes`, or `NtQuerySystemInformation(SystemMemoryListInformation)`).
- Sampled by the write-behind thread (already running every 200-500 ms), cached for callers.

### 3.2 PyCauset's own footprint
Track what PyCauset holds that is hard to give back: private bytes (pool, RAM-backed storage),
estimated dirty bytes of its writable mappings (bytes written since the last flush, per view),
and resident parts. The pressure decision uses these, not the machine's raw "available" figure,
which on Windows counts clean mapped pages in a working set as used.

### 3.3 A dirty-data budget proportional to the disk
- The write-behind measures its own flush throughput (bytes / s) and keeps unwritten data at most
  ~1-2 s of it (a floor of ~256 MB, a ceiling of a small share of RAM).
- **Writers check in small steps**: today the throttle is checked by ParallelFor's calling thread
  between chunks, and a chunk of the 2M sprinkle writes ~1.5 GB (10 threads: ~15 GB in flight
  before any check). Kernels that write file-backed results call a cheap accounting hook every
  ~32-64 MB of output (`write_behind_account(bytes)`), which blocks while the budget is exceeded.
  First the sprinkle (`src/causet/Sprinkler.cpp`, its ParallelFor row loop), then the matmul and
  conversion writers.
- Linux already throttles writers of shared file mappings (balance_dirty_pages); there the danger
  is the resident set and cgroup limits (an OOM kill), not dirty pages. Measure before changing.

### 3.4 Resident parts that give way
Today each file mapping keeps a first part resident, sized once from the memory free when the
file is created (`resident_share` in WriteBehind.cpp: ~13 GB on the maintainer's machine), and
halved only when below the reserve. Instead: sized from the current footprint and pressure,
re-evaluated every pass, released entirely at "high" pressure, never grown while pressure is
"rising". The 2M run without it kept unwritten data at 0.3-0.5 GB.

### 3.5 Pausing
Pause writers while pressure is high **and** PyCauset is growing (its dirty or private bytes rose
in the last interval); resume when pressure falls. Remove the 5 s cap that disarms the pause
(`run()` in WriteBehind.cpp: `armed = false` after 5 s): it let the 8 GiB-reserve run carry on
writing. When other programs cause the pressure and PyCauset is not growing, it continues but
takes nothing more (no resident growth, minimal dirty budget).

### 3.6 Placement and temporaries
- `place_in_ram` (PersistentObject.cpp) asks the pressure-aware governor: a new object goes to a
  file when RAM after it would leave less than the OS's comfort level.
- The storage bound (in, core/MemoryPlan.hpp): the other entries plan as MEMORY_PLAN.md §6 proceeds.
- The integer matvec routes past 2^53 (catalog 294-295): an exact integer kernel over the stored
  rows (int128 sums), and OverflowError found without a dense temporary.

## 4. Proof: a test in the project, no external tool

`tests/scale/test_memory_safety.py` (behind `PYCAUSET_LONG`, documented in the gates):
- sizes itself from the machine: a causal set whose file is ~1.5-2x total RAM (or the cgroup's
  memory.max), then a sum and a matrix-vector pass;
- a sampler thread inside the test records every 100 ms: the OS pressure signal, available
  memory, PyCauset's dirty estimate and private bytes;
- asserts: no "high" pressure for longer than a few seconds, available memory never below the
  OS's low-memory level, unwritten data within the budget;
- a second variant with a **balloon**: a child process that holds ~40% of RAM (the user's browser
  and video), started mid-run; PyCauset must give way (resident parts released, writers paused)
  and the floor must hold;
- on Linux also inside a cgroup (`systemd-run --user --scope -p MemoryMax=...` or a container
  limit): no OOM kill, the run completes.
Only after this passes on Linux and Windows: the 2,000,000-element run on the maintainer's
machine (the sprinkle, the scans, the top-10 Pauli-Jordan values), with the test's sampler as the
record.

## 5. Order of work
1. Read MemoryGovernor.cpp, WriteBehind.cpp, PersistentObject.cpp (placement), Sprinkler.cpp,
   ParallelUtils.cpp (`run_chunks`'s throttle check), core/MemoryPlan.hpp.
2. Measure on the VM first (no change): a sprinkle at ~1.5x RAM with the sampler logging
   MemAvailable, Dirty, Writeback, PSI; record in LOG.md.
3. The pressure signal (3.1) and the footprint (3.2), Linux and Windows (Windows compiled by CI
   and by the next Windows session).
4. The dirty budget with fine-grained accounting (3.3), sprinkle first.
5. Dynamic resident parts (3.4), the pause (3.5), placement (3.6).
6. The test (4), then docs: Storage and Memory guide (what PyCauset guarantees, the setting,
   what it costs in speed), internals/Memory and Data.md.

## 5a. State (session 22, 2026-12-08)
Built on both platforms (Windows compiled by CI only): 3.1-3.6 and the test (§4) as written
above, with these details settled by the Linux measurements (LOG.md, session 22):
- the Linux release was a no-op (glibc ignores `POSIX_MADV_DONTNEED`); now `MADV_DONTNEED` after
  `msync`, and `MADV_PAGEOUT` while the pressure is rising (of a mapping written since its last
  pass only: a clean one paged out under a call that reads it kept the pressure up by itself);
- the pause ends when the level falls, or 2 s after PyCauset gave back all it can (nothing
  unwritten, no resident part): then the shortage is another program's and PyCauset goes on at
  the minimal budget, pausing again as soon as it grows (a pause that never ends would hang a
  run whenever another program holds the memory);
- the test judges with the OS's own figures read directly (psutil, PSI, the cgroup's files),
  not PyCauset's readings, so it can judge the old engine too (all four cases fail there).
Windows (session 23, the maintainer's machine in use): the `machine` case passes (n = 906,012,
a 48 GB file on 32 GB: never below the floor, max unwritten 434 MB, a 16 MB allocation p99
13 ms, min available 6.56 GB); the write budget counts reported bytes per file (catalog 428, 438).
The `balloon` case passes too (min available 3.85 GB), and the 2,000,000-element run completed
(a 233 GB file; min available 3.65 GB, a 16 MB allocation at most 11 ms; run at 10 of 20 threads
with pauses for temperature, so its times are not the §6 speed comparison). Left: the
writers that report nothing to the budget (matrix products into a file: bounded by the passes
and the machine's dirty-data signal; report them if Windows shows the modified list growing).

## 6. Done when
- The test passes on Linux (with and without a cgroup limit) and on Windows (the maintainer's
  machine, with the balloon).
- The 2M Windows run completes with available memory above the OS's low-memory level throughout
  and no external tool.
- Speed: the n = 10^6 numbers (sprinkle ~4 min, passes ~19 s, top 10 ~344 s on Windows) within
  ~10% (pausing only costs time when memory is actually short).
