# Time an operation under lazy evaluation

**Task:** measure how long an operation takes, when the line that asks for it returns at once
and the work happens later.

## Where the time goes

A product of two dense matrices is lazy: it is not computed when you ask for it but when its
values are first read. Here `A.dot(A)` ([`A.dot`](../../docs/functions/pycauset.dot.md); `A @ A`
is the same product) returns at once, and
[`is_lazy`](../../docs/classes/matrix/pycauset.MatrixBase.md) says whether a matrix is still
waiting to be computed:

```pycon
>>> import pycauset as pc
>>> A = pc.ones((1500, 1500))
>>> P = A.dot(A)
>>> P.is_lazy
True
>>> B = 2.0 * P
>>> B[0, 0]
3000.0
>>> P.is_lazy
False
```

Nothing was multiplied until `B[0, 0]` read a value. Timing the line `P = A.dot(A)` therefore
measures almost nothing. The cost appears at the first line that reads the values, which may
be much further down: a print, or a [`pc.save`](../../docs/functions/pycauset.save.md). A save
that seems slow is often a product being computed
([[guides/howto/Progress and Ctrl-C|Stop a long computation and see its progress]]).

## Timing fairly

Put [`pc.materialize`](../../docs/functions/pycauset.materialize.md) inside the timed region. It
computes a lazy result, and nothing else, so the measurement covers the work:

```pycon
>>> import time
>>> t0 = time.perf_counter()
>>> Q = pc.materialize(A.dot(A))
>>> elapsed = time.perf_counter() - t0
>>> print(f"the product took {elapsed:.1f} s")
the product took ... s
>>> Q.is_lazy
False
```

## Three more things that distort a measurement

**Some uses never compute the whole product.** Multiplying a product `P = A.dot(A)` by a vector
gives the right answer without ever forming `P`: it is done as `A.dot(A.dot(v))`, two cheap
matrix-vector products. So a timer around such a use measures much less than "compute `P`,
then use it":

```pycon
>>> v = pc.ones(1500)
>>> P = A.dot(A)
>>> y = P.dot(v)
>>> P.is_lazy
True
```

**Computed results are kept.** Results computed from a matrix, such as its
[eigenvalues](../../docs/functions/pycauset.eigvalsh.md) and its LU or SVD factors, are kept with
it, and asking again returns them at once, also from another call (`det` after `solve`,
`norm(A, 2)` after `cond`). An edit to the matrix drops them. Time the first call, or a fresh matrix.

**The first call is slower** (the code and data are not yet in the caches). Run the measurement
a few times and keep the best, which [`timeit`](https://docs.python.org/3/library/timeit.html)
does for you: `timeit.repeat(lambda: pc.materialize(A.dot(A)), number=1, repeat=5)`.

## See also

- [[docs/functions/pycauset.materialize.md|pycauset.materialize]]
- [[guides/Lazy Evaluation|Lazy Evaluation]], which lists what is deferred and why
- [[guides/Performance Guide|Performance Guide]]
- [[guides/howto/Progress and Ctrl-C|Stop a long computation and see its progress]]
- [[guides/howto/Save and Reload|Save and reload]]
