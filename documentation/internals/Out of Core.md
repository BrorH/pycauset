# Out of Core

How PyCauset works with matrices larger than RAM: the storage is memory-mapped and the
kernels run on it; the operating system pages data in and out.

## Placement

Each object is placed once, when it is made ([[internals/Memory and Data|Memory and Data]]): in
RAM when it is below the memory threshold and fits the free RAM (minus a safety margin; the
container's or batch job's cgroup limit counts), otherwise in a memory-mapped temporary file.
Nothing is moved later.

## Execution

Every kernel reads its operands' storage and writes its result's in place, mapped or not.
For file-backed objects the OS reads pages on first touch and drops clean ones under memory
pressure. Results of a call that does not fit in RAM are placed in files, so element-wise
operations, reductions, matrix-vector products, `eigvals_arnoldi`, matmul and the causal-matrix
products work on data larger than RAM (as fast as the disk and the access pattern allow). The
kernels that scan a causal matrix front to back read it with explicit reads instead (below).

## Explicit reads

Reading a file through its mapping stops at ~2 GB/s on the maintainer's NVMe (Samsung 970 EVO),
whatever the prefetch shape (session 13), while the drive delivers ~3.45 GB/s to direct reads of
4 MB with about 20 in flight (`benchmarks/disk_read_probe.py`: 3.47-3.51 GB/s with 20 readers on
one overlapped handle; 32 readers 3.1, 64 readers 2.0). So the kernels that scan large storage
front to back, the bit row pass (`C @ v`, `v @ C`, row and column sums, the Pauli-Jordan
products of `eigvals_arnoldi`), the relation count and the chain-rank walk (`longest_chain`,
`layers`: 256-row blocks on the calling thread, the next block read while the column tasks
push the current one), read their rows through a
`core::RangeReader` (`core/RangeReader.hpp`): each worker asks for its range piece by piece
(whole rows: ~4 MB, at least the kernel's 128-row block) and gets a pointer, into the mapping or
into its own buffer, and asks for the next piece before computing on the current one (double
buffering: every worker keeps a read in flight). The kernel's loop is the same for every route,
and so are the values (the same bytes either way). The bit row pass spreads the ranges in the
resident part (below) evenly among those read from disk, so their compute overlaps the reads.

The route is chosen once per operand per call, on the calling thread, from the storage alone,
and recorded in the kernel log (`pc.last_io_trace`'s `kernels`): `io.explicit`, or
`io.mapped: <reason>`:

| Route | When |
|---|---|
| `mapped: RAM` (not logged) | RAM storage |
| `mapped: written copy-on-write file` | a loaded file written since it was loaded: its written pages are private memory, not in the file (save or copy it to read it explicitly again) |
| `mapped: explicit reads off` | switched off (`pc._native._set_explicit_reads(0)`, for measurements) |
| `mapped: no read handle (...)` | a file below 64 MiB when it was mapped (`small when mapped`), on a volume with sectors above 4 KiB (`sector size`), or the handle could not be opened (`reopen failed`) |
| `mapped: small` | below 64 MiB now (the minimum was raised after the file was mapped) |
| `mapped: fits in memory` | the file and the memory reserve fit in the available memory: the mapping reads it from the file cache at memory speed |
| `mapped: not Windows` | Linux (R1): the page cache and read-ahead as before |
| `explicit` | otherwise (out of core on Windows) |

On the explicit route the reads are direct (`FILE_FLAG_NO_BUFFERING`), on one handle per file
opened for overlapped I/O when the file is mapped (`ReOpenFile` on the mapping's handle: never by
name, since a save may later rename another file over it). Direct reads cost the CPU nothing
(0.02 CPU-seconds per GB; a cached read of pages in the file cache cost ~1.5, taken from the
kernels' compute) and always run at the disk's speed; requests start on a 4 KiB sector and the
reader returns the piece at its offset in the buffer. They bypass the file cache, so before the
call reads a file through a shared mapping (a fresh result: the sprinkle writes through the
mapping; element writes) the mapping's dirty pages are written to the file
(`FlushViewOfFile`, under the write-behind's lock, retried while another write holds the pages;
any other failure raises). The resident part is read through the mapping (memory speed after the
first pass). At most 24 reads are in flight in the process. A read that fails or comes back short
raises `OSError` naming the file offset, never stale bytes and never a change of route.

Measured at n = 10^6 (the 62.5 GB causal matrix, 15.8 GB resident; 2026-12-06): a Pauli-Jordan
product (one pass of `eigvals_arnoldi`) 27.3 s mapped -> 14.6 s explicit, row sums 26.8 -> 14.5 s;
the disk at 2.8-3.0 GB/s for the whole pass, the CPU below half. Longest chain and layers
29.5 -> 22.9 s. The drive's temperature limits long runs: the maintainer's 970 EVO (no heatsink)
slows itself to ~0.6-0.9 GB/s for minutes after about two minutes at 2.5+ GB/s (its controller
sensor near 100 C), so the top-10 eigenvalues (31 passes, 12 minutes) gained only 766 -> 696-801 s:
throttled 27-44% of the time, at ~2.35 GB/s otherwise. The mapped route's ~1.8 GB/s stayed below
that limit. A cooled drive keeps the full rate.

## Keeping the machine responsive: write-behind

Pages a kernel writes into a mapped result stay in the process until the OS evicts them, and
evicting a written page means writing it to disk first. A kernel writing faster than that
fills the free memory, and then every program waits for the disk: `C @ C` at n = 200,000 (a
77 GB result on a 32 GB Windows machine) froze the machine for minutes. Measured at n = 140,000
(a 39 GB result): the available memory fell at the write rate, ~170 MB/s, from 26.7 GB to the
1.2 GB floor in 163 s, with the process's private memory flat at 0.8 GB.

`core/WriteBehind.hpp` keeps the **memory reserve** free (`pycauset.set_memory_reserve`; the
placement margin, 10% of RAM, at most 2 GiB): while the mapped files could fill the memory left
above the reserve, a background thread writes their dirty pages to disk every half second and
releases them from the process (they stay in the system's file cache, reusable without a disk
wait); below the reserve, kernels also pause between chunks: a pause ends after a second
without the available memory improving, and after five seconds in any case (other programs
may hold that memory). With it the same run kept at least 14.5 GB available throughout
and finished in 258 s. Values never depend on it.

Reading fills the memory the same way: pages read through a mapping stay in the process until
something releases them. The passes therefore release read pages too, and cover opened files
(copy-on-write mappings: nothing to write, their untouched pages go back to the file cache).
Before that, scans of an opened 62.5 GB causal matrix on the 32 GB machine took the available
memory to 0.1 GB and 42-71 s each; with the release 36 s, at least 19 GB available.

## The resident part

A cyclic scan of a file larger than RAM (an eigensolver's matrix-vector products) finds
nothing of the previous pass in memory: when it starts again the file cache holds the end of
the file. Each file mapping therefore keeps its first bytes out of the release, as many as fit
in three quarters of the memory available above twice the reserve when it is mapped (less
what earlier mappings were given). Every pass then reads that part from memory and only the
rest from disk: 15.8 of the 62.5 GB on the 32 GB machine, 26 s a pass instead of 36. Whenever
the available memory falls below the reserve the parts are halved (another program, or a
kernel's own memory, needs it); they do not grow back. The pages are not locked, so no
privilege or locked-memory limit is involved: where the system takes them anyway, the scan
reads them from disk again. On Linux the kernel's page cache decides what stays (clean file
pages are reclaimed without help), so the release and the resident part are Windows behaviour;
`mlock` would need a raised `RLIMIT_MEMLOCK` (64 KiB to 8 MiB by default) and is not used.
Values never depend on any of it.

## Ctrl-C and progress

`core/LongRun.hpp`: after each chunk it processes, ParallelFor's calling thread calls
`long_run_tick` (at most every 100 ms for the process): the poll function the bindings register
checks Python's signals (taking the GIL only for that), and a pending interrupt throws
`pycauset::interrupted` through ParallelFor's error path (the other chunks stop; the binding
raises `KeyboardInterrupt`); loops running longer than 5 s report their fraction of items done
and the time left to the progress function (one stderr line; `pycauset.set_progress`). Chunks
are ~16 per thread, so a chunk bounds both latencies. On one thread (`set_num_threads(1)`,
`OMP_NUM_THREADS=1`) the loop runs in the caller in 16 parts with the same call after each.
Loops of fewer than 32 items and work outside ParallelFor (a LAPACK call, a serial loop) are
not interruptible.

## Hints

Callers can declare an access pattern (`pycauset.MemoryHint`, `matrix.hint(h)`); the
block-matrix layer prefetches and drops leaves. No kernel issues a `MemoryHint`. On the mapped route a
`RangeReader` asks for read-ahead of the bytes to come (`core::read_ahead`, 64 MB, renewed when
half are read): the bit row pass, the relation count and the chain-rank walk.

## Observing it

With `pc.set_io_trace(True)` (off by default), `pc.last_io_trace(op)` lists each operand's storage (`"memory"`, `"file"`, `"temp"`) and the
kernels that ran. To exercise the out-of-core placement in tests, a huge safety margin makes
the governor see no free RAM (`tests/engine/test_out_of_core.py`).
