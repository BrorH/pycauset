# Time an operation under lazy evaluation

**Task:** measure how long an operation takes, when the line that asks for it returns at once
and the work happens later.

## Where the time goes

A dense product of float matrices is a recipe until its values are needed. Timing the line
`P = A @ A` measures almost nothing; the cost appears at the first line that reads `P`, which may
be a `save` much further down:

```python
import os
import tempfile
import time

import numpy as np
import pycauset as pc

rng = np.random.default_rng(0)
A = pc.matrix(rng.standard_normal((1500, 1500)))

t0 = time.perf_counter()
P = A @ A                    # a recipe: A is kept, nothing is multiplied
B = 2.0 * P                  # a factor on top of the recipe
t1 = time.perf_counter()
print(P.is_lazy, B.is_lazy)  # True True

with tempfile.TemporaryDirectory() as tmp:
    pc.save(B, os.path.join(tmp, "B.pycauset"))   # the product is computed here
t2 = time.perf_counter()
print(P.is_lazy)             # False: P now holds its values
print(t1 - t0 < t2 - t1)     # True
```

On a 10-core Windows PC the first two lines took 0.4 ms together and the save 50 ms, of which
about 27 ms is the matrix product (NumPy's `a @ a` on the same machine: 27 ms). Nothing was
slow; the bill arrived at the save. The same happens with `np.asarray(B)`, `print(B)` or
`pc.eigvalsh(B)`: whichever line first needs the values pays for them.

## Timing fairly

Put `pc.materialize` inside the timed region. It computes a lazy result (and only that), so the
measurement covers the work and nothing else:

```python
t0 = time.perf_counter()
Q = pc.materialize(A @ A)
elapsed = time.perf_counter() - t0      # the product itself
print(Q.is_lazy)                        # False
```

Three more things can distort a measurement:

- **Derived values are cached.** The second `pc.eigvalsh(S)` of the same matrix returns the
  kept result (0.25 ms after a 175 ms solve at n = 1500 on the machine above). Time a fresh
  matrix, or the first call only.
- **Some reads never compute the whole product.** `P @ v` of a lazy product is `A @ (A @ v)`, two
  matrix-vector products instead of a matrix product, and an element of an integer product such
  as the path counts `(C @ C)[x, y]` is one row against one column:

```python
v = pc.vector(rng.standard_normal(1500))
P = A @ A
y = P @ v                 # two matrix-vector products
print(P.is_lazy)          # True: P was never formed

c = pc.causet(n=3000, seed=1)
K = c.C @ c.C             # path counts, lazy
print(K[0, 2999], K.is_lazy)   # 2902 True
```

- **The first call warms up.** Integer operations measure their operands' value bounds once
  (one pass, kept afterwards), and a new result's memory costs a page fault per 4 KB until the
  memory pool can hand back freed blocks of the same size. Repeat a measurement and keep the
  best, as `timeit` does.

## Why

Laziness pays twice: a chain like `2 * (A @ B)` is one product plus a factor instead of two full
passes, and some questions (`P @ v`, `sum(P)`, `trace(P)`, single path counts) never need the
whole product at all. The price is that time shows up where the values are first read. Results
are the same either way: a lazy result holds exactly the values the eager one would.

During a long forced evaluation the progress line names the stage, for example
`pycauset save: computing a lazy result`, so a slow save that is really a product says so.

## See also

- [[docs/functions/pycauset.materialize.md|pycauset.materialize]]
- [[guides/Lazy Evaluation|Lazy Evaluation]]
- [[guides/Performance Guide|Performance Guide]]
- [[guides/howto/Progress and Ctrl-C|Stop a long computation and see its progress]]
- [[guides/howto/Save and Reload|Save and reload]]
