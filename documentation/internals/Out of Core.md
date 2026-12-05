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
pressure; nothing in the engine copies tiles or reads files explicitly. Results of a call
that does not fit in RAM are placed in files, so element-wise operations, reductions,
matrix-vector products, `eigvals_arnoldi`, matmul and the causal-matrix products work on
data larger than RAM (as fast as the disk and the access pattern allow).

Exception, today: the LAPACK operations (`solve`, `inv`, `determinant`, `cholesky`, `qr`,
`lu`, `svd`, `lstsq`, `eigh`, `eig`) copy the whole operand into a heap work buffer, which is
not checked against free RAM (review 3.5 C-4). On data larger than RAM they need that much
memory.

(Until session 9 a tiled `StreamingManager` ran dense same-dtype matmul and `+ - * /` when
operands and result did not fit in RAM. It was slower than paging in every case measured
and allocated about 1.6x the free RAM, so it is gone; review 3.5.)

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
block-matrix layer prefetches and drops leaves. No kernel issues a `MemoryHint`; two kernels
that scan a file-backed causal matrix row by row ask for read-ahead of the rows to come
(`core::read_ahead`: the bit matrix-vector product in `CpuSolverMatvec.cpp`, the row scans of
`CausalMatrix.cpp`).

## Observing it

With `pc.set_io_trace(True)` (off by default), `pc.last_io_trace(op)` lists each operand's storage (`"memory"`, `"file"`, `"temp"`) and the
kernels that ran. To exercise the out-of-core placement in tests, a huge safety margin makes
the governor see no free RAM (`tests/engine/test_out_of_core.py`).
