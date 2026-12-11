# Save and reload, with everything attached

**Task:** keep a matrix or a causal set on disk and get it back later exactly as it was: its
values, class, dtype, its provenance (spacetime and seed), and the expensive things already
computed from it.

## A causal set

```python
import os
import tempfile
import time

import numpy as np
import pycauset as pc

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "diamond.pycauset")

c = pc.causet(n=1000, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=42)
pc.save(c, path)

d = pc.load(path)
print(repr(d))   # <CausalSet n=1000 spacetime=MinkowskiDiamond(dimension=4) seed=42>
print(d.seed, round(d.density, 1), d.spacetime)   # 42 7639.4 MinkowskiDiamond(dimension=4)
print(np.array_equal(d.coordinates(), c.coordinates()))   # True
```

The file holds the causal matrix's bits and the recipe of the sprinkle (spacetime and seed), not
the coordinates: `coordinates()` regenerates them from the seed, so a 10^6-element set does not
carry 32 MB of coordinates in its file.

## A matrix, with its derived values

An eigendecomposition, an inverse, the extreme values: results computed from a matrix are kept
with it (derived values) and saved with it. After `load` they are not recomputed:

```python
rng = np.random.default_rng(1)
a = rng.standard_normal((1000, 1000))
S = pc.symmetric(a + a.T)
w = pc.eigvalsh(S)                      # a LAPACK solve, O(n^3)

p = os.path.join(tmp.name, "S.pycauset")
pc.save(S, p)
S2 = pc.load(p)
t = time.perf_counter()
w2 = pc.eigvalsh(S2)                    # read from the file, not solved again
print(time.perf_counter() - t < 0.05, np.array_equal(pc.to_numpy(w), pc.to_numpy(w2)))  # True True
print(type(S2).__name__, S2.backing_file == p)   # SymmetricMatrix True
```

The class and the view are saved too. A scaled matrix `3.0 * S` is saved as `S`'s values plus the
factor 3, the same number of bytes as `S`, and comes back as the same lazy view:

```python
V = 3.0 * S
pv = os.path.join(tmp.name, "V.pycauset")
pc.save(V, pv)
V2 = pc.load(pv)
print(V2.is_lazy, os.path.getsize(pv) == os.path.getsize(p))   # True True
```

## Loading is mapping

`pc.load` maps the file into memory in a few milliseconds, whatever its size; pages are read when
they are used. Writing into the loaded object changes the object, never the file (save it again
to keep the change):

```python
S2[0, 0] = 100.0
print(pc.load(p)[0, 0] == S[0, 0])      # True: the file is unchanged
```

## Checking a file

`save` writes a checksum of the values. `verify=True` reads the whole file once and refuses one
that changed since it was saved; it is off by default because it costs a full read:

```python
q = os.path.join(tmp.name, "damaged.pycauset")
pc.save(S, q)
with open(q, "r+b") as f:               # flip one bit in the payload
    f.seek(5000)
    byte = f.read(1)[0]
    f.seek(5000)
    f.write(bytes([byte ^ 1]))
try:
    pc.load(q, verify=True)
except ValueError:
    print("damaged file refused")       # damaged file refused

del d, S2, V2                           # release the mapped files
tmp.cleanup()
```

`CausalSet.load(path, verify=True)` does the same for a causal set, where one flipped bit is a
different order.

## Why

A `.pycauset` file is a snapshot: a 4 KB header, the payload in the engine's own layout (so a save
is a straight write and a load a straight map), and a metadata block with the class, dtype, view,
provenance, checksum and derived values. A lazy result is computed for the save (this is the save
that seems to take long: see [[guides/howto/Time an Operation|Time an operation under lazy
evaluation]]). The write is atomic: the old file is replaced only once the new one is complete,
so a crash mid-save leaves the previous version intact.

Derived values are only reused when they still describe the values: `load` checks the payload
against the checksum before it attaches them, and a write into the object drops them.

## See also

- [[docs/functions/pycauset.save.md|pycauset.save]],
  [[docs/functions/pycauset.load.md|pycauset.load]],
  [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]
- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]]
- [[guides/The PyCauset File Format|The PyCauset File Format]]
- [[guides/Saving and Loading Data|Saving and Loading Data]]
- [[guides/howto/Convert to and from NumPy|Convert to and from NumPy]]
