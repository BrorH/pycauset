# Control threads and memory

**Task:** decide how many cores PyCauset uses, how much RAM it may take and where its files go.

None of these settings changes a result, only how fast it comes and where it is stored.

## Threads

By default PyCauset uses every core of the machine (the limit of a container or of `taskset`
counts, if there is one). [`pc.set_num_threads`](../../docs/functions/pycauset.set_num_threads.md)
sets another count and
[`pc.get_num_threads`](../../docs/functions/pycauset.get_num_threads.md) reads it:

```pycon
>>> import pycauset as pc
>>> before = pc.get_num_threads()
>>> half = max(1, before // 2)
>>> pc.set_num_threads(half)
>>> pc.get_num_threads() == half
True
>>> pc.set_num_threads(before)
```

One setting controls all computations. For dense linear algebra the library never uses more
threads than there are physical cores, as that is faster ([[guides/Performance Guide|Performance
Guide]]).

The default follows these environment variables when they are set, which is enough for a job
that runs one thread per process:

| variable | effect |
|---|---|
| `OPENBLAS_NUM_THREADS` | the default thread count |
| `OMP_NUM_THREADS` | the default thread count, if the first is not set |

## Memory

Each of these settings is a number of bytes, and `None` restores its default.

- **Threshold:** a new matrix larger than this goes to a temporary file instead of RAM
  ([[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]).
- **Reserve:** the RAM PyCauset leaves free for the rest of the machine.
- **Pool:** how much freed memory PyCauset keeps to reuse for the next result of the same size.
  This speeds up loops. There is rarely a reason to change it.

| setting | default | read | change |
|---|---|---|---|
| threshold | 1 GiB | [`get_memory_threshold`](../../docs/functions/pycauset.get_memory_threshold.md) | [`set_memory_threshold`](../../docs/functions/pycauset.set_memory_threshold.md) |
| reserve | 10% of the RAM the process may use, at most 2 GiB | [`get_memory_reserve`](../../docs/functions/pycauset.get_memory_reserve.md) | [`set_memory_reserve`](../../docs/functions/pycauset.set_memory_reserve.md) |
| pool | 256 MiB | [`get_memory_pool`](../../docs/functions/pycauset.get_memory_pool.md) | [`set_memory_pool`](../../docs/functions/pycauset.set_memory_pool.md) (`0` turns it off) |

```pycon
>>> pc.get_memory_threshold()
1073741824
>>> pc.get_memory_pool()
{'limit': 268435456, 'held': ...}
```

`limit` is the pool's size and `held` is how much of it is kept at the moment. To change a
setting, give the number of bytes, for example
`pc.set_memory_threshold(256 * 1024**2)` for 256 MiB.

A matrix smaller than the threshold is placed in RAM if it fits in the free RAM minus the
reserve, and in a file otherwise. It never moves after it is made.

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

## See where the operands were

To see whether an operation's inputs were in RAM or in files, turn on the IO trace with
[`pc.set_io_trace`](../../docs/functions/pycauset.set_io_trace.md), run the call, and read the
record with [`pc.last_io_trace`](../../docs/functions/pycauset.last_io_trace.md). The record
also lists the routines that ran, under `kernels`, named for the library's developers:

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
  [[docs/functions/pycauset.set_memory_threshold.md|pycauset.set_memory_threshold]],
  [[docs/functions/pycauset.set_memory_reserve.md|pycauset.set_memory_reserve]],
  [[docs/functions/pycauset.set_memory_pool.md|pycauset.set_memory_pool]]
- [[docs/functions/pycauset.set_backing_dir.md|pycauset.set_backing_dir]],
  [[docs/functions/pycauset.set_io_trace.md|pycauset.set_io_trace]]
- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]
- [[guides/Advanced Usage|Advanced Usage]]
- [[guides/Performance Guide|Performance Guide]]
