# Work with a matrix bigger than RAM

**Task:** build and analyse a matrix that does not fit in memory, such as the causal matrix of a
million-element causal set (62.5 GB of bits).

## Nothing to switch on

There is nothing to do: a matrix too big for RAM is kept in a temporary file on disk, and your
code is the same as for one in RAM. A new matrix goes to a file when it does not fit in the free
RAM less a reserve, or past a memory limit if you set one
([[guides/howto/Threads and Memory|Control threads and memory]]).

To see it on a small example, set the limit with
[`pc.set_memory_limit`](../../docs/functions/pycauset.set_memory_limit.md) to 1 MiB, less than
the process already holds, so that every new matrix of 1 MiB or more goes to a file (smaller
ones always stay in RAM). The function returns the new value. A matrix's
[`backing_file`](../../docs/classes/matrix/pycauset.MatrixBase.md) is `":memory:"` when it is in
RAM and the path of its file otherwise:

```pycon
>>> import pycauset as pc
>>> pc.set_memory_limit(1024 * 1024)
1048576
>>> c = pc.spacetime.MinkowskiDiamond(4).sprinkle(8000, seed=1)
>>> c.C.backing_file
'...pycauset-tmp'
```

The causal matrix of 8000 elements takes one bit per pair, 8000²/16 bytes or 4 MB, more than
the limit leaves room for, so it went to a file. Nothing else changes:
the set answers the same questions as one in RAM. Here are the dimension estimated from the
order ([`myrheim_meyer_dimension`](../../docs/classes/spacetime/pycauset.CausalSet.md#myrheim_meyer_dimension))
and the length of a longest chain ([`longest_chain`](../../docs/classes/spacetime/pycauset.CausalSet.md#longest_chain)):

```pycon
>>> round(c.myrheim_meyer_dimension(), 2)
3.97
>>> len(c.longest_chain())
18
```

Passing `None` takes the limit away again (the function returns the limit now in effect, `None`):

```pycon
>>> pc.set_memory_limit(None)
```

The file is deleted when the object is gone, and a killed run leaves nothing behind.

## At scale

The same program at n = 10^6 writes a 62.5 GB file. Where the files go is a setting,
[`pc.set_backing_dir`](../../docs/functions/pycauset.set_backing_dir.md): point it at a fast
disk with room for them, before the first set is made. This script is too large to run here:

```py
import pycauset as pc

pc.set_backing_dir("scratch")
c = pc.spacetime.MinkowskiDiamond(4).sprinkle(1_000_000, seed=1)
c.myrheim_meyer_dimension()
c.longest_chain()
c.layers()
pc.eigvalsh(0.5j * (c.C - c.C.T), k=10)
pc.save(c, "diamond_1e6.pycauset")
```

The last two lines before the save are the Pauli-Jordan matrix and its 10 largest eigenvalues
([[guides/howto/Pauli-Jordan Spectrum|Compute the Pauli-Jordan spectrum]]). The times in the
table are from a 10-core Windows PC with 32 GB of RAM and an NVMe drive
([BENCHMARKS.md](https://github.com/BrorH/pycauset/blob/main/BENCHMARKS.md), "Bigger than RAM"):

| step at n = 10^6 (4D diamond) | seconds | process memory |
|---|---|---|
| sprinkle (writes the 62.5 GB causal matrix) | 198 | 0.85 GB |
| Myrheim-Meyer dimension | 26 | 0.83 GB |
| longest chain | 29 | 0.83 GB |
| layers | 29 | 0.85 GB |
| 10 largest eigenvalues | 344 | about 1 GB more, for the solver's basis |

!!! tip "Disk space"
    A new file reserves its full size when it is made. If the disk has too little room, the call
    raises `MemoryError` at once, naming the bytes it needs and the bytes free, and leaves no
    file behind.

## What works for a matrix on disk

These read the data in passes, so a file of any size works and the disk's read speed sets the
pace:

- element-wise arithmetic and comparisons, sums and other reductions, matrix-vector products;
- the causal-set methods [`links`](../../docs/classes/spacetime/pycauset.CausalSet.md#links),
  [`layers`](../../docs/classes/spacetime/pycauset.CausalSet.md#layers),
  [`longest_chain`](../../docs/classes/spacetime/pycauset.CausalSet.md#longest_chain) and
  [`relation_fraction`](../../docs/classes/spacetime/pycauset.CausalSet.md#relation_fraction);
- [`pc.save`](../../docs/functions/pycauset.save.md) and
  [`pc.load`](../../docs/functions/pycauset.load.md);
- the few largest eigenvalues, with `k=`: [`pc.eigvalsh`](../../docs/functions/pycauset.eigvalsh.md),
  [`pc.eigh`](../../docs/functions/pycauset.eigh.md), [`pc.eig`](../../docs/functions/pycauset.eig.md)
  and [`pc.eigvals_arnoldi`](../../docs/functions/pycauset.eigvals_arnoldi.md);
- solving, inverting and factoring with an LU or Cholesky factor
  ([`pc.solve`](../../docs/functions/pycauset.solve.md), [`pc.inv`](../../docs/functions/pycauset.inv.md),
  [`pc.det`](../../docs/functions/pycauset.det.md), [`pc.lu`](../../docs/functions/pycauset.lu.md),
  [`pc.cholesky`](../../docs/functions/pycauset.cholesky.md)): past about 256 MiB the factor is
  built a few column slabs at a time in about 400 MB of RAM and written to a file. The cost
  still grows as n^3, so at n = 10^6 they are out of reach in any case.

These need the matrix in RAM:

- All the eigenvalues or the SVD ([`pc.eig`](../../docs/functions/pycauset.eig.md),
  [`pc.eigvals`](../../docs/functions/pycauset.eigvals.md), [`pc.svd`](../../docs/functions/pycauset.svd.md),
  and `eigh` or `eigvalsh` without `k`): they need a dense copy and working space. One that
  does not fit is refused before it starts, with a `MemoryError` that points to `k`.
- [`pc.qr`](../../docs/functions/pycauset.qr.md), [`pc.lstsq`](../../docs/functions/pycauset.lstsq.md)
  and the matrix functions (`expm`, `sqrtm`, `logm`), refused the same way when they do not fit.
- Exports to NumPy: `np.asarray(C)` of a matrix that does not fit in the free RAM raises
  `MemoryError` instead of swapping the machine to a halt.

## See also

- [[docs/functions/pycauset.set_memory_limit.md|pycauset.set_memory_limit]],
  [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]],
  [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]]
- [[guides/howto/Threads and Memory|Control threads and memory]]
- [[guides/howto/Progress and Ctrl-C|Stop a long computation and see its progress]]
- [[guides/howto/Save and Reload|Save and reload]]
- [[guides/Storage and Memory|Storage and Memory]]
- [[internals/Out of Core|Out of Core (internals)]]
