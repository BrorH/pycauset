# Explicit reads for out-of-core scans (R1, maintainer 2026-12-06)

Status: built (session 19, 2026-12-06); the description of record is documentation/internals/Out of
Core.md, "Explicit reads". This file keeps the design history.

## As built, and what the measurements changed

The adversarial review (five lenses, 2026-12-06) amended the design below; measurements then
changed it further:
1. **One overlapped handle per file, opened at map time** (a synchronous handle serializes its
   reads; a lazily opened one fails after a save renamed another file over the loaded one).
2. **Direct reads, not cached ones.** Cached reads looked attractive (coherent with the mapping,
   no flush, no alignment) and matched direct reads in the probe, but in the kernel they lost:
   reads of pages already in the file cache cost ~1.5 CPU-seconds per GB (13 cores busy at
   6.3 GB/s), taken from the kernels' compute; the Pauli-Jordan pass was 21.6 s cached against
   19.7 s direct (and 27.3 mapped). Direct reads cost 0.02 CPU-s/GB. So direct reads, 4 KiB-aligned,
   with the shared mapping flushed once per call (checked, outside the write-behind's lock; pages
   being written hold it off for at most a second in all, ERROR_LOCK_VIOLATION, and the call then
   reads through the mapping: `mapped: being written (flush held off)`).
3. **Pieces of at least the kernel's 128-row block** (4 MB pieces held ~32 top rows at n = 10^6:
   blocks shrank and the scatter buffer's tiles were reloaded 4x: CPU-bound, 23.7 s).
4. **Double buffering** (read-then-compute left ~7 of 20 workers reading: 2.3 GB/s): 21.6 -> 19.7 s.
5. **Resident ranges interleaved among the disk ranges** (scheduled last, they ran compute-bound
   with the disk idle at the end of each pass): 19.7 -> 14.6 s.

Result at n = 10^6: Pauli-Jordan pass 27.3 -> 14.6 s (1.87x), row sums 26.8 -> 14.5 s (1.85x),
relation count 27.4 -> 17.1 s, longest chain and layers 29.5 -> 22.9 s (the chain-rank walk:
one reader on the calling thread, the next 256-row block read while the column tasks push the
current one); values bitwise identical on both routes (tests/engine/test_explicit_reads.py).
6. **Flush once per storage version** (a FlushViewOfFile of a clean 62.5 GB view still scans it:
   seconds per call, paid by each of the eigensolver's 31 passes: 696 s where the passes predicted
   ~470).
7. **The drive's thermal limit**: the 970 EVO throttles to ~0.6-0.9 GB/s for minutes after ~2
   minutes at 2.5+ GB/s, so the 12-minute top-10 eigenvalues gained only 766 -> 696-801 s
   (throttled 27-44% of the phase). Short scans keep the gain; long runs need a cooled drive.
Memory: two buffers per reader (4-16 MB at n = 10^6), up to ~0.7 GB at 20-24 workers.

## Why

Out-of-core scans of a 1,000,000-element causal set (a 62.5 GB bit-packed causal matrix on the
maintainer's Windows machine: 32 GB RAM, Samsung 970 EVO NVMe) read the file through its memory
mapping at 1.55-1.80 GB/s with the CPU ~50% idle (session 19 monitor). Session 13 showed the
mapping is the ceiling (~2.0 GB/s whatever the prefetch shape; concurrent prefetches on one mapping
serialize: 0.45-0.77 GB/s). Unbuffered explicit reads of the same file (session 19,
`benchmarks/disk_read_probe.py`, each of S threads reading its own contiguous range with synchronous
4 MB reads):

| block | 1 stream | 2-8 streams | 16-64 streams |
|---|---|---|---|
| 1 MB | 2.11 | 1.81-2.41 | 1.74-1.85 |
| 4 MB | 2.52 | 3.40-3.47 | 3.29-3.36 |
| 16 MB | 3.06 | 3.46-3.48 | 2.63-3.25 |

Sustained (3 x 60 GB, 16 streams x 4 MB): 3.45-3.47 GB/s, NVMe 57 -> 74 C (warning 84 C), no
throttling within a minute. CPU load during unbuffered reads: under 15%.

So each kernel worker reading its own row range with synchronous 4 MB unbuffered reads reaches the
drive's ceiling with up to 64 ranges in parallel; no shared I/O scheduler, no overlapped I/O.
Expected: every out-of-core pass ~1.7x faster (top-10 Pauli-Jordan at n = 10^6: 766 s -> ~450 s).

## Rules it must keep

- Values never depend on the I/O route: the kernels' row-range cuts and summation order stay; only
  where the bytes come from changes (identical bytes, identical values).
- One code path per operation: the route is decided in the storage layer, once per call, and the
  kernel loop is the same for every route (it reads through a pointer the reader returns).
- No silent fallbacks: the route is a documented rule and shows in `pc.last_io_trace`.
- The machine stays responsive: buffers are small (4-8 MB per worker, ~100-200 MB in all).
- Ctrl-C and progress unchanged: reads happen inside ParallelFor chunks; a 4 MB read takes ~1-2 ms.
- Windows: process-wide state in a .cpp; buffers of 128 KiB+ not from the heap per call.

## Design

### Storage layer: `core::RangeReader` (as designed; since E1c it is `io::StoredRows::Cursor`, core/StoredRows.hpp and src/core/ReadRoute.cpp)

```cpp
// Bytes [pos, pos + len) of a storage's data, front to back, for a kernel scanning large
// storage. Construct per (worker, range); get() is called with non-decreasing pos.
class RangeReader {
public:
    RangeReader(const MemoryMapper& m, uint64_t begin, uint64_t end);
    const char* get(uint64_t pos, uint64_t len);   // pointer valid until the next get()
    bool explicit_route() const;
};
```

Route, decided once in the constructor:
1. **Mapped** (the pointer into the mapping, as today) when: the storage is RAM (heap) or empty;
   explicit reads are switched off (`_set_io_hints`, for A/B timing); the range is below a minimum
   size (64 MiB: small scans gain nothing); or the storage is a loaded (copy-on-write) file that
   this process has written since mapping (a sticky `written` flag set in bump_version when
   `private_`: its private pages are not in the file).
2. **Explicit** otherwise. For shared writable storage (temporary files, fresh results: the sprinkle
   writes rows without bump_version) the constructor first flushes the view's range
   (`FlushViewOfFile` / `msync(MS_SYNC)`), so the file holds every byte the mapping holds.

In the explicit route, `get(pos, len)`:
- **Resident prefix**: when `[pos, pos+len)` lies inside the view's resident part (the first `keep`
  bytes the write-behind keeps out of the release; read through an atomic snapshot, never under the
  write-behind mutex), return the mapped pointer (memory speed after the first pass).
- Otherwise read `[file_offset + pos, file_offset + pos + len)` rounded out to 4096 bytes with one
  synchronous positioned read into the reader's aligned buffer and return buffer + delta.
  Windows: a read handle from `ReOpenFile(hFile_, GENERIC_READ, SHARE_ALL,
  FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN)`, created lazily once per mapper (never
  reopened by name: a save may have renamed another file over it). Linux: `pread` on a file
  descriptor the mapper keeps for files of 64 MiB or more (through the page cache: coherent with
  MAP_SHARED, no O_DIRECT, no msync needed; unmeasured at scale on Linux). A short read past the
  end of file is fine (the request's tail is padding).
- Buffers: one aligned buffer per pool thread (VirtualAlloc / aligned_alloc, thread-local, grown to
  the largest request, kept for the thread's life).

### Kernels (only the n = 10^6 workloads' scans change)

- `bit_rows_pass` (CpuSolverMatvec.cpp): C @ v, v @ C, row and column sums, the Pauli-Jordan
  closure. Each range p reads its rows in pieces of whole rows of ~4 MB through a RangeReader and
  runs the existing block / tile loop on a BitRows rebased to the piece. The `cut` (range
  boundaries) and the per-range buffer merge stay; the read-ahead call goes.
- `count_ones` (Reductions.cpp): the relation count, ranges of whole rows read the same way
  (integer sums: order free).
- `ranks_triangle` (CausalMatrix.cpp): longest chain and layers: the serial block walk reads each
  256-row block through one RangeReader on the calling thread (the column-range ParallelFor then
  reads the block from the buffer); a progress tick per block.

Everything else stays on the mapping (dense / packed float kernels, BLAS, exports, LAPACK copies,
small-n kernels).

Since the R2 week the dense readers of a file past the memory walk it too, their values taken from
the walk's piece (`values::Reader::from_stored` where the bytes are not the values as they are):
the reductions' flat span (StreamFamily.hpp `flat_total`), their merged parts (`PartRows`, a cursor per part: a whole matrix's
tiles, the columns' parts of whole rows; lines along the rows are read by the band walk), `ooc::panel_gemm` (A @ v, A @ X), the solver matvec's stored
panels and its blocked row reader (another dtype than the result's: pieces of whole ?gemv blocks),
and half precision's row tiles and transposed panels (CpuMatvecHalf.cpp). Pieces never move a value:
they are groups of the kernel's own blocks or parts.

### Observability and switches

- `pc.last_io_trace(op)` lists the route per operand ("explicit", "mapped", "mapped: written
  copy-on-write file", "mapped: RAM").
- `_set_io_hints(write_behind, read_ahead, resident, explicit_reads=True)`.

### Tests

- Values identical between the routes (explicit forced at small sizes by a test-only minimum size of
  0): file-backed causal matrices of n = 1..3000 (rows crossing 4096-byte boundaries, the 64-byte
  header offset), C @ v, v @ C, row / column sums, relation count, chain, layers, the closure
  product; also right after the sprinkle (dirty mapped pages), after element writes to a temporary
  file, and for a loaded file before and after a write (the written one must take the mapped route).
- Rename hazard: save a new file over a loaded one; the loaded object's explicit reads still read
  its old file.
- Ctrl-C during an explicit scan; progress.
- Scale: `benchmarks/out_of_core.py --n 1000000` before / after (BENCHMARKS.md), with the NVMe
  temperature.

### Fast save (step 2, separate)

The save copies the payload with serial 64 MiB writes sourced from the mapping, then a second serial
checksum pass. Step 2: read the source through RangeReader, write in order (NTFS valid-data-length
rule), compute the checksum in the same pass.
