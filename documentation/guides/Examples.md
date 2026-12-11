# Examples

Worked studies, each from a question to an answer, using several parts of the library
together. They are small enough to run in a second or two each; change `n` to scale them up,
which is what the engine is for. For one-task recipes ("how do I solve a linear system"), see
the [[guides/howto/index|how-to recipes]].

```python
import os
import tempfile

import numpy as np
import pycauset as pc
from pycauset.spacetime import MinkowskiDiamond
```

## 1. Order plus number is geometry

The central claim of causal set theory is that the order and the number of elements determine
the geometry: volume is counting, and the causal structure is the order. A 2D sprinkle tests
it directly. The open interval between two related events $x \prec y$ is, in the continuum, a
diamond of volume $\tau^2/2$, where $\tau$ is the proper time between them; a sprinkle at
density $\rho$ should put about $\rho\tau^2/2$ elements inside it.

```python
c = pc.causet(n=4000, seed=3)
xy = c.coordinates()                 # (t, x) of every element, regenerated from the seed
rng = np.random.default_rng(0)

for _ in range(4):
    x = int(rng.integers(0, 1000))
    future = c.future(x)
    y = int(future[len(future) // 2])                 # some event in the future of x
    dt, dx = xy[y] - xy[x]
    expected = c.density * (dt**2 - dx**2) / 2        # rho * tau^2 / 2
    print(x, y, len(c.interval(x, y)), round(expected))
# 850 3104 342 354
# 636 2975 299 342
# 511 2876 510 501
# 269 2663 665 676
```

The counts match the continuum volumes to within the Poisson fluctuation $\sqrt{\rho V}$
(about 20 here). Nothing in `interval` knows about coordinates: it intersects a row and a
column of the causal matrix.

## 2. Two estimates of the dimension

The Myrheim-Meyer estimator reads the dimension from the fraction of related pairs. A second,
independent estimate comes from the height: in $d$ dimensions the longest chain through a
fixed region grows like $n^{1/d}$. Each is one call per sprinkle:

```python
for d in (2, 4):
    st = MinkowskiDiamond(d)
    sets = {n: pc.causet(n=n, spacetime=st, seed=1) for n in (1000, 4000, 16000)}
    heights = [len(s.longest_chain()) for s in sets.values()]
    slope = np.polyfit(np.log(list(sets)), np.log(heights), 1)[0]
    mm = sets[16000].myrheim_meyer_dimension()
    print(d, heights, round(1 / slope, 2), round(mm, 2))
# 2 [57, 121, 251] 1.87 2.02
# 4 [10, 15, 22] 3.52 3.99
```

Myrheim-Meyer is accurate already at these sizes. The height estimate is rough (three sizes,
one seed each, and corrections to $n^{1/d}$ that decay slowly in $n$), but it tells the
dimensions apart from a completely different statistic. [[guides/Analyzing a Causal Set|Analyzing a Causal Set]] has the error
bars of the first.

## 3. The Sorkin-Johnston spectrum of a large set

The Pauli-Jordan matrix $i\Delta = \tfrac{i}{2}(C - C^T)$ of a 2D sprinkle is a view over the
bits of `C`, and its largest eigenpairs come from a Krylov solver that only multiplies it with
vectors. At n = 20,000 a dense complex $i\Delta$ would be 6.4 GB; here nothing $n \times n$
besides the 25 MB of bits exists:

```python
c = pc.causet(n=20_000, seed=1)
iD = pc.pauli_jordan(c)                      # lazy: AntiSymmetricMatrix over C's bits
w, V = pc.eigh(iD, k=10)                     # the 10 eigenpairs of largest magnitude
w, V = np.asarray(w), np.asarray(V)
print(V.shape)                               # (20000, 10)
k = np.arange(1, 6)
print((w[::2] * 2 * np.pi * k / c.n).round(2))   # [1.34 1.   1.03 1.   1.01]
```

The positive eigenvalues come out as $\lambda_k \approx n / (2\pi k)$ beyond the first, the
same law the full spectrum of a small set shows (the figure in
[[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]). On a 10-core Windows PC (i9-10850K) the
sprinkle and the ten eigenpairs take about a second; at a million elements, from a file twice
the size of RAM, the same call took minutes (BENCHMARKS.md, "Bigger than RAM").

## 4. Structure through a computation: the link graph's Laplacian

The links of a causal set form an undirected graph once direction is forgotten. Its Laplacian
$\Lambda = D - A$, with $A = L + L^T$ and $D$ the diagonal of degrees, is symmetric, and
PyCauset keeps it symmetric at every step, storing one triangle:

```python
s = pc.causet(n=300, seed=5)
L = s.links()                          # TriangularMatrix, bool
A = L + L.T                            # SymmetricMatrix: bool + bool counts, in int8
degree = pc.sum(A, axis=1)             # DenseVector, int64
lap = pc.diag(degree) - A              # SymmetricMatrix, int64
print(type(A).__name__, type(lap).__name__, lap.dtype)   # SymmetricMatrix SymmetricMatrix int64

w = np.asarray(pc.eigvalsh(lap))       # symmetric: the symmetric eigensolver, no check needed
print(int((abs(w) < 1e-9).sum()))      # 1: one zero eigenvalue, so the link graph is connected
print(round(w[1], 3))                  # 1.19: the spectral gap
```

`L + L.T` of a bool matrix counts (`True + True` is 2), one of the few deliberate departures
from NumPy ([[guides/Differences from NumPy|Differences from NumPy]]); here no pair is both a
link and its reverse, so the counts are 0 and 1.

## 5. A set bigger than RAM, in miniature

The route a million-element study takes, at a size that runs in a moment: matrices above the
memory threshold live in memory-mapped files, a saved set is one file, and loading it maps the
file instead of reading it. Lowering the threshold to 1 MB sends this small set down that
route:

```python
previous = pc.get_memory_threshold()
pc.set_memory_threshold(1024**2)               # objects above 1 MB go to files

with tempfile.TemporaryDirectory() as folder:
    c = pc.causet(n=8000, spacetime=MinkowskiDiamond(4), seed=1)   # 4 MB of bits: a file
    path = os.path.join(folder, "run1.pycauset")
    c.save(path)

    later = pc.load(path)                       # maps the file: milliseconds at any size
    print(repr(later))     # <CausalSet n=8000 spacetime=MinkowskiDiamond(dimension=4) seed=1>
    print(round(later.myrheim_meyer_dimension(), 2))            # 3.98
    print(np.asarray(pc.eigvalsh(pc.pauli_jordan(later), k=2)).round(1))   # [ 2273.1 -2273.1]
    del c, later                                # release the files before the folder goes

pc.set_memory_threshold(previous)
```

At n = 1,000,000 the same code writes a 62.5 GB file and each analysis streams through it
once; the times on a 32 GB machine are in [[guides/Causal Sets|Causal Sets]], "Large causal
sets", and [[guides/Storage and Memory|Storage and Memory]] explains where the files go.

## See also

- [[guides/Causal Sets|Causal Sets]] and [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]
- [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]: every operation of the engine
- [[guides/Matrix Guide|Matrix Guide]]: the structure classes
- [[guides/Lazy Evaluation|Lazy Evaluation]]: which results are views and recipes
- [[guides/howto/index|How-to recipes]]
