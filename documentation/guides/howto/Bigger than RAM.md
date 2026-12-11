# Work with a matrix bigger than RAM

**Task:** build and analyse a matrix that does not fit in memory, such as the causal matrix of a
million-element causal set (62.5 GB of bits).

## Nothing to switch on

Every new matrix is placed when it is made: in RAM if it is below the memory threshold (1 GiB by
default) and fits in the free RAM, otherwise in a memory-mapped temporary file. The code is the
same either way. To see it on a small example, lower the threshold:

```python
import numpy as np
import pycauset as pc

default = pc.get_memory_threshold()
print(default)                          # 1073741824
pc.set_memory_threshold(1024 * 1024)    # anything above 1 MiB goes to a file

c = pc.causet(n=8000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
C = c.C                                 # 8000^2 / 16 bytes = 4 MB of bits
print(C.backing_file.endswith(".pycauset-tmp"), C.is_temporary)   # True True

print(round(c.myrheim_meyer_dimension(), 2))   # 3.98
print(len(c.longest_chain()))                  # 18
w = pc.eigvalsh(pc.pauli_jordan(c), k=4)       # top 4, through products only
print(np.round(pc.to_numpy(w), 2))   # [ 2273.08 -2273.08  1268.17 -1268.17]

pc.set_memory_threshold(default)
```

`backing_file` is `":memory:"` for an object in RAM and the file's path otherwise. A temporary file
lives in the backing directory (`.pycauset` in the working directory at import, unless you call
`pc.set_backing_dir`) and is deleted with the last object that uses it. Its name leaves the
directory as soon as it is made, so it never shows in a listing and a killed run leaves nothing
behind.

## At scale

The same program at n = 10^6 is a 62.5 GB file. Point the backing directory at a fast disk with
room, once, right after the import:

```py
import pycauset as pc

pc.set_backing_dir("D:/scratch")                       # an NVMe drive with 70 GB free
c = pc.causet(n=1_000_000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
print(c.myrheim_meyer_dimension())
w = pc.eigvals_arnoldi(0.5 * (c.C - c.C.T), 10)        # 15 passes over the file
pc.save(c, "D:/runs/diamond_1e6.pycauset")            # keep it
```

(This block is not run by the documentation tests.) Measured on a 10-core Windows PC with 32 GB
of RAM and an NVMe drive (BENCHMARKS.md, "Bigger than RAM" and "With the block eigensolver"):

| step at n = 10^6 (4D diamond) | seconds | process memory |
|---|---|---|
| sprinkle (writes the 58.2 GiB causal matrix) | 198 | 0.85 GB |
| relation count (Myrheim-Meyer dimension 4.001) | 26 | 0.83 GB |
| longest chain (height 69) | 29 | 0.83 GB |
| layers | 29 | 0.85 GB |
| top 10 eigenvalues of `0.5 * (C - C.T)` | 344 | the solver's basis, about 1 GB, plus read buffers |

The same matrix as a NumPy bool array would be 1 TB, as float64 8 TB.

## What works out of core, and what does not

Operations that stream over the data work at any size: element-wise arithmetic and comparisons,
sums and other reductions, matrix-vector products, the causal-set methods (`links`, `layers`,
`longest_chain`, `relation_fraction`), `save` and `load`, and the top-k eigensolvers
(`eigvalsh(A, k=...)`, `eigh(A, k=...)`, `eigvals_arnoldi`). Each pass reads the file once; the
disk's read speed sets the pace.

The full eigendecompositions (`eigh`, `eigvalsh`, `eig`, `eigvals` without `k`) and the SVD hand
a dense copy to LAPACK, so the matrix and LAPACK's workspace must fit in RAM; an eigensolve that
cannot fit is refused before it starts, with a `MemoryError` that points to `k`. Factorizations
(`solve`, `inv`, `det`, `qr`) cost O(n^3) operations and are meant for matrices that fit in RAM:
at n = 10^6 that is 10^18 operations, out of reach for any library. Exports to NumPy are guarded
too: `np.asarray(C)` of a matrix that does not fit in free RAM raises `MemoryError` instead of
swapping the machine to a halt.

## Why

PyCauset is built for the worst case first: every algorithm assumes the matrix might be on disk.
The operating system pages a mapped file in and out, and PyCauset adds what a mapping alone
lacks: long scans use direct reads with many requests in flight, new results go to files when
RAM runs short, and a memory reserve (10% of RAM, at most 2 GiB) stays free so the machine stays
usable while a run is going. Ctrl-C stops these calls (one LAPACK routine runs to its end first), and a progress line
appears after 5 seconds.

!!! tip "Disk space"
    A new file reserves its full size when it is made. If the disk has too little room, the call
    raises `MemoryError` at once, naming the bytes it needs and the bytes free, and leaves no
    file behind.

## See also

- [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]],
  [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]],
  [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]
- [[guides/howto/Threads and Memory|Control threads and memory]]
- [[guides/howto/Progress and Ctrl-C|Stop a long computation and see its progress]]
- [[guides/howto/Save and Reload|Save and reload]]
- [[guides/Storage and Memory|Storage and Memory]]
- [[internals/Out of Core|Out of Core (internals)]]
