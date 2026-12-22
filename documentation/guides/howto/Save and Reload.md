# Save and reload

**Task:** keep a matrix or a causal set on disk and get it back later as it was: its values, its
class and dtype, and for a causal set where it came from.

## A causal set

[`pc.save`](../../docs/functions/pycauset.save.md) writes an object to a `.pycauset` file and
[`pc.load`](../../docs/functions/pycauset.load.md) opens it again. Here the object is a small
causal set, sprinkled into a two-dimensional
[`MinkowskiDiamond`](../../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md):

```pycon
>>> import pycauset as pc
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(100, seed=1)
>>> pc.save(c, "diamond.pycauset")
>>> d = pc.load("diamond.pycauset")
>>> d
<CausalSet n=100 points in MinkowskiDiamond(dimension=2) seed=1>
```

The file holds the sprinkled points, with the spacetime and the seed.
[`d.coordinates()`](../../docs/classes/spacetime/pycauset.CausalSet.md#coordinates) reads them
back, the same points as before:

```pycon
>>> d.coordinates()[0]
array([0.03415568, 0.00358439])
>>> c.coordinates()[0]
array([0.03415568, 0.00358439])
```

## A matrix

Saving a matrix keeps its class and dtype. Results already computed from it, such as its
eigenvalues, are saved in the file too, so after loading they come back without being computed
again:

```pycon
>>> S = pc.symmetric([ [2.0, 1.0], [1.0, 3.0] ])
>>> pc.eigvalsh(S)
DenseVector([1.38196601, 3.61803399], dtype=float64)
>>> pc.save(S, "S.pycauset")
>>> S2 = pc.load("S.pycauset")
>>> S2
SymmetricMatrix([[2., 1.],
                 [1., 3.]], dtype=float64)
>>> pc.eigvalsh(S2)
DenseVector([1.38196601, 3.61803399], dtype=float64)
```

Writing to the matrix drops such saved results, since they would no longer be true.

## Loading is immediate

[`pc.load`](../../docs/functions/pycauset.load.md) returns at once and reads values only when you use them, so a file larger than RAM
opens just as quickly, unless it carries results computed before the save, which one read of
the file checks first ([[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]).

Writing into a loaded object changes the object, never the file. Save it again to keep the
change:

```pycon
>>> S2[0, 0] = 100.0
>>> pc.load("S.pycauset")[0, 0]
2.0
```

The changed values are held in RAM. To change a loaded matrix larger than the free RAM, work on
its [`copy()`](../../docs/classes/matrix/pycauset.MatrixBase.md), which lives in a temporary
file if it is too big for RAM.

## Load options

| call | what it does |
|---|---|
| [`pc.load(path)`](../../docs/functions/pycauset.load.md) | opens the file; values are read when used |
| [`pc.load(path, verify=True)`](../../docs/functions/pycauset.load.md) | reads the whole file once and checks it against the checksum saved with it; a file changed or damaged since it was saved raises `ValueError` |

## What a save does

- Saving a large product such as `A.dot(B)`, which PyCauset computes only when it is first used
  ([[guides/Lazy Evaluation|Lazy Evaluation]]), computes it, so the save takes as long as the
  product. [[guides/howto/Time an Operation|Time an operation under lazy evaluation]]
  explains where the time goes.
- The write is atomic: the old file is replaced only once the new one is complete, so a crash
  during a save leaves the previous version intact.

[[guides/The PyCauset File Format|The PyCauset File Format]] describes the file.

## See also

- [[docs/functions/pycauset.save.md|pycauset.save]],
  [[docs/functions/pycauset.load.md|pycauset.load]],
  [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]
- [[docs/classes/spacetime/pycauset.CausalSet.md|pycauset.CausalSet]]
- [[guides/The PyCauset File Format|The PyCauset File Format]]
- [[guides/Saving and Loading Data|Saving and Loading Data]]
- [[guides/howto/Convert to and from NumPy|Convert to and from NumPy]]
