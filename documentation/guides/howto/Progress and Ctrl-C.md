# Stop a long computation and see its progress

**Task:** know how far a long call has got and how long it has left, and stop it cleanly when you
change your mind.

## The progress line

A PyCauset call that runs longer than 5 seconds shows a progress bar on stderr, with the name of
the operation, the share done, the time spent and an estimate of the time left. The bar is erased
when the call ends. A call with several stages, such as a save that first computes a product
that was not computed yet ([[guides/howto/Time an Operation|Time an operation under lazy
evaluation]]), shows a bar for each stage in turn. Where no estimate can be made, as in an
eigensolver that cannot tell how many passes remain, the bar says the time left is unknown.
The first estimate for a call may be rough.

## Turning it off

For logs and batch jobs, turn the bar off with
[`pc.set_progress`](../../docs/functions/pycauset.set_progress.md). Each call returns the setting
it replaced, so the second call here returns `False`, the setting the first one made:

```pycon
>>> import pycauset as pc
>>> _ = pc.set_progress(False)
>>> pc.set_progress(True)
False
```

## Ctrl-C

Press Ctrl-C and the call stops within about a second and raises `KeyboardInterrupt`, as any
Python code does, and its temporary results are deleted. A script can catch the exception with
`try` and `except KeyboardInterrupt` to keep what it has finished. The exception is the group of
calls below.

!!! note "Dense decompositions run to the end"
    Once started, these cannot be stopped from inside: the eigenvalues and eigenvectors of a
    whole matrix, without `k` ([`pc.eigh`](../../docs/functions/pycauset.eigh.md),
    [`pc.eigvalsh`](../../docs/functions/pycauset.eigvalsh.md)), the SVD
    ([`pc.svd`](../../docs/functions/pycauset.svd.md)) and what is built on it, and
    [`pc.qr`](../../docs/functions/pycauset.qr.md),
    [`pc.lstsq`](../../docs/functions/pycauset.lstsq.md) and
    [`pc.cholesky`](../../docs/functions/pycauset.cholesky.md). Ctrl-C then prints a notice at
    once saying that the call will stop when its current step ends, and the `KeyboardInterrupt`
    follows.

## See also

- [[docs/functions/pycauset.set_progress.md|pycauset.set_progress]]
- [[guides/howto/Time an Operation|Time an operation under lazy evaluation]]
- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]
- [[guides/Storage and Memory|Storage and Memory]]
