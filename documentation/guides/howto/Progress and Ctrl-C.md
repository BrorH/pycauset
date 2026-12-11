# Stop a long computation and see its progress

**Task:** know how far a long call has got and how long it has left, and stop it cleanly when you
change your mind.

## The progress line

Any PyCauset call that runs longer than 5 seconds draws one line on stderr, rewritten twice a
second and erased when the call ends:

```text
pycauset eigenvalues          [#########-----------]  44%  1 min 05 s spent, ~1 min 21 s left
```

It names the operation (`eigenvalues`, `determinant`, `matrix product`, `sprinkling`, `save`,
`export to NumPy`, ...), the share done, the time spent and an estimate of the time left. A call
of several stages names the stage, each with its own bar:

```text
pycauset save: computing a lazy result  [#########-----------]  45%  4 s spent, ~5 s left
pycauset save: writing                  [####----------------]  21%  9 s spent, ~31 s left
```

The first of these two lines is how a lazy product announces that a save is really a
multiplication (see [[guides/howto/Time an Operation|Time an operation under lazy evaluation]]).
Where no estimate can be made, for instance in an iterative eigensolver that cannot tell how
many passes remain, the bar shows a moving block and `time left unknown`.

Turn it off for logs and batch jobs, and back on afterwards; `set_progress` returns the previous
setting:

```python
import pycauset as pc

previous = pc.set_progress(False)
c = pc.causet(n=5000, seed=1)       # no progress line, whatever the duration
pc.set_progress(previous)
```

## Ctrl-C

Press Ctrl-C and the call raises `KeyboardInterrupt`, as any Python code does. Its temporary
results are deleted. The engine computes on its
own threads while the Python thread watches, so the interrupt is seen at once: loops check
between their pieces, large products between panels, and LU (behind `solve`, `det`, `inv`)
between its steps. Measured on a 20-thread machine, a dense product at n = 11,000, `solve`, `det` and `inv` stopped
within 0.5 to 1.3 s, and the top-k eigensolvers within about 0.6 s.

A script can catch it and keep what it has:

```python
import numpy as np

results = {}
try:
    for n in (1000, 2000):
        c = pc.causet(n=n, seed=n)
        results[n] = c.myrheim_meyer_dimension()
except KeyboardInterrupt:
    print("stopped; kept", sorted(results))
print({n: round(d, 2) for n, d in results.items()})   # {1000: 2.01, 2000: 1.98}
```

!!! note "One LAPACK routine runs to its end"
    A single LAPACK call cannot be stopped from inside. The dense eigensolvers (`eigh`,
    `eigvalsh`, `eig`, `eigvals` without `k`), `svd` and what uses it (`svdvals`, `pinv`,
    `matrix_rank`, `cond`, `norm(A, 2)`), `qr`, `lstsq` and `cholesky` stop when their routine
    ends. Ctrl-C then prints at once, for example
    `pycauset eigenvalues: stopping (Ctrl-C) when its current BLAS / LAPACK step ends, in about 25 s`,
    and the `KeyboardInterrupt` follows.

## Why

Large causal sets mean calls of minutes, not milliseconds. A call that gives no sign of life and
cannot be stopped forces you to kill the interpreter and lose everything in it. For a single LAPACK
routine the progress line estimates the share done from the routine's work and this machine's
speed on the last call of its kind, so the first estimate is rough and later ones close.

## See also

- [[docs/functions/pycauset.set_progress.md|pycauset.set_progress]]
- [[guides/howto/Time an Operation|Time an operation under lazy evaluation]]
- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]
- [[guides/Storage and Memory|Storage and Memory]]
