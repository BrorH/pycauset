# Control threads and memory

**Task:** decide how many cores PyCauset uses, how much RAM it may take and where its files go.

None of these settings changes a result, only how fast it comes and where it is stored.

## Threads

By default PyCauset uses every CPU it may run on (a container's or `taskset`'s limit counts).
On a shared machine, or with several Python processes side by side, give it fewer. [`pc.set_num_threads`](../../docs/functions/pycauset.set_num_threads.md)
sets another count and
[`pc.get_num_threads`](../../docs/functions/pycauset.get_num_threads.md) reads it:

```pycon
>>> import pycauset as pc
>>> before = pc.get_num_threads()
>>> pc.set_num_threads(1)
>>> pc.get_num_threads()
1
>>> pc.set_num_threads(before)
```

One setting controls all computations. (Dense linear algebra stops at the number of physical
cores even when more threads are allowed, since hyperthreads make it slower:
[[guides/Advanced Usage|Advanced Usage]], "Threads".)

When set, these environment variables give the default, for example `OMP_NUM_THREADS=4` for
each process of a batch job:

| variable | effect |
|---|---|
| `OPENBLAS_NUM_THREADS` | the default thread count |
| `OMP_NUM_THREADS` | the default thread count, if the first is not set |

## Memory

The defaults suit most work, and no setting changes a result. Two are worth knowing:

- **Reserve** (default 10% of the RAM, at most 2 GiB): the RAM PyCauset leaves free for the rest
  of the machine. Raise it when other programs need room.
- **Limit** (default none): the most memory PyCauset holds, for a machine shared with other
  work. Past it, new matrices go to temporary files instead of RAM
  ([[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]).

A new matrix lives in RAM while it fits in the free RAM less the reserve (and within the limit,
when one is set); otherwise it goes to a temporary file. A matrix below 1 MiB always stays in
RAM. It never moves after it is made. Both settings take a number of bytes, and `None` restores
the default:

```pycon
>>> pc.get_memory_limit()
>>> pc.set_memory_limit(8 * 1024**3)
8589934592
>>> pc.set_memory_limit(None)
```

| setting | read | change |
|---|---|---|
| limit | [`get_memory_limit`](../../docs/functions/pycauset.get_memory_limit.md) | [`set_memory_limit`](../../docs/functions/pycauset.set_memory_limit.md) |
| reserve | [`get_memory_reserve`](../../docs/functions/pycauset.get_memory_reserve.md) | [`set_memory_reserve`](../../docs/functions/pycauset.set_memory_reserve.md) |
| pool: freed memory kept for reuse by the next result of the same size (256 MiB; rarely worth changing) | [`get_memory_pool`](../../docs/functions/pycauset.get_memory_pool.md) | [`set_memory_pool`](../../docs/functions/pycauset.set_memory_pool.md) (`0` turns it off) |

## Where the files go

Matrices placed in files go to the backing directory, a `.pycauset` folder in the working
directory unless you choose another with
[`pc.set_backing_dir`](../../docs/functions/pycauset.set_backing_dir.md). Call it right after
the import, before a large matrix is made, with a fast disk that has room for your largest
matrices:

```py
pc.set_backing_dir("scratch")
```

A file that does not fit raises `MemoryError` at once instead of filling the disk.

## In a batch job

A batch script (Slurm, PBS, a cron job) can set the defaults through the environment, read once
at import, without changing the code:

| variable | effect |
|---|---|
| `PYCAUSET_BACKING_DIR` | the backing directory, e.g. `$TMPDIR` or a node's local scratch disk instead of a home directory with a quota |
| `PYCAUSET_MEMORY_LIMIT` | the memory limit, in bytes (`4e9`) or with K, M, G or T (`16G`); not 0 (unset: none) |
| `PYCAUSET_PROGRESS` | `off`, `bar` (one line rewritten in place) or `log` (a plain line once a minute) |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` | the thread count (above) |

```sh
export PYCAUSET_BACKING_DIR="$TMPDIR/pycauset" PYCAUSET_MEMORY_LIMIT=16G OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python run.py 2> run.log
```

Without `PYCAUSET_PROGRESS`, the progress of a long call is the rewritten line in a terminal or a
notebook, and a plain line once a minute when the error output goes to a file, so a log does not
fill with progress frames. A value PyCauset cannot read stops the import with an error naming
the variable.

## See where the operands were

When a call is much slower than you expect, the usual reason is that an operand was in a file
rather than in RAM. To check, turn on the IO trace with
[`pc.set_io_trace`](../../docs/functions/pycauset.set_io_trace.md), run the call, and read the
record with [`pc.last_io_trace`](../../docs/functions/pycauset.last_io_trace.md); `"memory"`
means RAM, `"file"` or `"temp"` a file:

```pycon
>>> A = pc.ones((200, 200))
>>> _ = pc.set_io_trace(True)
>>> C = pc.matmul(A, A)
>>> _ = pc.set_io_trace(False)
>>> trace = pc.last_io_trace()
>>> trace["op"]
'matmul'
>>> [operand["storage"] for operand in trace["operands"]]
['memory', 'memory']
```

## See also

- [[docs/functions/pycauset.set_num_threads.md|pycauset.set_num_threads]],
  [[docs/functions/pycauset.set_memory_limit.md|pycauset.set_memory_limit]],
  [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]],
  [[docs/functions/pycauset.set_memory_pool.md|pycauset.set_memory_pool]]
- [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]],
  [[docs/functions/pycauset.set_io_trace.md|pycauset.set_io_trace]]
- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]
- [[guides/Advanced Usage|Advanced Usage]]
- [[guides/Performance Guide|Performance Guide]]
