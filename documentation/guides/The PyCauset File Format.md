# The PyCauset File Format

A `.pycauset` file is what `pc.save` writes: one file per object, which you can copy, rename and
send. This page is the user's view of it: what the file holds, how the attributes of a matrix
(class, dtype, view, seed, computed results) travel through operations and through a save and a
load, how the checksum guards the values, and why opening a 60 GB file takes milliseconds. The
exact byte layout, for tool writers, is in
[[internals/PyCauset Container Format|PyCauset Container Format]].

## Four parts

![The parts of a saved matrix file: header, payload, derived values, metadata](../docs/assets/figures/pycauset_file_layout.png)

1. **The header** (4,096 bytes). The magic `PYCAUSET`, the format version, and two copies of the
   pointers to the other parts, each with its own CRC, so a damaged copy has a backup.
2. **The payload**: the stored values, exactly as the matrix holds them in memory: a
   `TriangularMatrix` stores its strict upper triangle, a causal matrix one bit per pair, a
   `DiagonalMatrix` its diagonal, an `IdentityMatrix` nothing. It starts at byte 4,096, aligned for
   memory mapping, so a load maps it in place instead of reading it.
3. **Derived values** (when there are any): computed results that are matrices or vectors, such
   as a saved inverse or eigenvalue vector, stored after the payload in the same format.
4. **The metadata**: a small typed map that says what the payload means, with a CRC of its own.

The figure is a real file: a 256 x 256 float64 matrix saved after `pc.inv(A)`. Its payload is
256 x 256 x 8 = 524,288 bytes, and the inverse takes the same again.

## Look inside one

Nothing about the format is hidden. The header can be read with the standard library:

```python
import os
import struct
import tempfile
from pathlib import Path

import numpy as np
import pycauset as pc

tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
d = Path(tmp.name)

c = pc.causet(1000, seed=1)
pc.save(c, d / "c.pycauset")

with open(d / "c.pycauset", "rb") as f:
    head = f.read(4096)
magic, version = head[:8], struct.unpack_from("<I", head, 8)[0]
print(magic, version)                           # b'PYCAUSET' 1

# Slot A: generation, payload offset and length, metadata offset and length
gen, p_off, p_len, m_off, m_len = struct.unpack_from("<5Q", head, 16)
print(p_off, p_len)                             # 4096 66432
print(os.path.getsize(d / "c.pycauset") == m_off + m_len)  # True
```

The payload of a causal set of 1,000 elements is its 499,500 relations as bits, each row of the
triangle padded to whole 64-bit words: 66,432 bytes, against 8 MB for the same matrix as NumPy
float64. The file adds 4 KB of header and a few hundred bytes of metadata.

## The metadata

Decoded, the metadata of a causal set of 10 elements saved with `pc.causet(10, seed=5).save(path)`
reads:

```text
{
  "object_type": "CausalSet",
  "n": 10,
  "spacetime": {"type": "MinkowskiDiamond", "args": {"dimension": 2}},
  "seed": 5,
  "embedded": true,
  "seed_kept": true,
  "rows": 10,
  "cols": 10,
  "structure": "triangular",
  "has_diagonal": false,
  "dtype": "bool",
  "view": {"is_conjugated": false, "is_transposed": false, "scalar": {"real": 1.0, "imag": 0.0}},
  "payload_layout": {"kind": "raw_triangular", "params": {}},
  "payload_uuid": "79634f404eb2417e89fece424c83d87f",
  "payload_checksum": "406bd59dbc68c4e0"
}
```

and of `3 * pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]).T`, a transposed view with a factor:

```text
{
  "rows": 2, "cols": 2, "structure": "dense", "dtype": "float64", "seed": 0,
  "view": {"is_conjugated": false, "is_transposed": true, "scalar": {"real": 3.0, "imag": 0.0}},
  "payload_layout": {"kind": "raw_dense", "params": {}},
  "payload_uuid": "7a6f748b0c354ae993285d5636f4f615",
  "payload_checksum": "051e56110a763682"
}
```

What the keys mean:

| Key | Meaning |
|---|---|
| `rows`, `cols` | the shape |
| `structure` | the class: `dense`, `triangular`, `symmetric`, `antisymmetric`, `hermitian`, `diagonal`, `identity`, `vector`, ... |
| `has_diagonal` | for a triangle: whether the diagonal is stored (a causal matrix's is not) |
| `dtype` | the element type, PyCauset's name for it |
| `view` | the factor, transpose and conjugation applied to the stored values |
| `seed` | the random seed the stored values were generated with (0: none) |
| `payload_checksum` | a 64-bit hash of the payload bytes, checked by `load(verify=True)` |
| `payload_uuid` | a fresh identifier per save; a block matrix pins its blocks by it |
| `object_type`, `n`, `spacetime`, `embedded`, `seed_kept` | a causal set: its size, its region, and whether the seed still describes the stored order |
| `derived`, `derived_objects`, `derived_for`, `derived_engine` | saved results (below) |
| `block_manifest` | a block matrix: its partition and the files of its blocks |

Readers ignore keys they do not know.

## How attributes travel

A PyCauset matrix carries more than its values: the class it belongs to, its dtype, a view
(factor, transpose, conjugation), sometimes a seed, and results computed from it. There is no
separate attribute store: the class is the structure, and each of these lives with the storage.
Here is what happens to each through an operation, a copy and a save:

| Attribute | Through an operation | Through `.copy()` | Through save and load |
|---|---|---|---|
| class (structure) | follows the operation's rule: `S + S` of two symmetric matrices is symmetric, `S @ S` dense, `D @ D` of two diagonals diagonal, `C @ C` of a causal matrix triangular | kept | kept |
| dtype | NumPy's promotion (`int32 + float32` is float64), with the smallest integer that holds the result (`C @ C` is int8 for small n) | kept | kept |
| view: factor, `.T`, `.conj()` | a view of a view folds into one (`2 * (3 * A)` has factor 6); a computed result has none | written into the values | kept as a view |
| lazy closure or product (`C - C.T`, `A @ B`) | read directly where it can be | stored | stored (the save computes it) |
| seed | kept by views of the same storage (`C.T`); a computed result has none | dropped | kept |
| causal set's spacetime and coordinates | | | kept while the order is the sprinkle's; after a write into `c.C`, the order alone |
| derived values (determinant, inverse, ...) | answered for scaled and transposed views where the math allows (`det(2.5 * A)` from `det(A)`) | not carried | kept, for the same build and the same values |
| a write into the matrix | discards its derived values (a causal set's seed and coordinates too) | | the file is never changed by it |

In code:

```python
S = pc.symmetric([ [2.0, 1.0], [1.0, 3.0] ])
print(type(S + S).__name__, type(S @ S).__name__)   # SymmetricMatrix DenseMatrix

C = pc.causal_matrix(6, seed=1)
print(C.seed, C.T.seed, (C @ C).seed)               # 1 1 0
print(type(C @ C).__name__, (C @ C).dtype)          # TriangularMatrix int8

pc.save(C.T, d / "CT.pycauset")
X = pc.load(d / "CT.pycauset")
print(type(X).__name__, X.is_transposed(), X.seed)  # TriangularMatrix True 1
```

The [[guides/Matrix Guide|Matrix Guide]] lists what each operation returns for each class, and
[[guides/Lazy Evaluation|Lazy Evaluation]] which results are views.

## Derived values in a file

Results that PyCauset keeps with a matrix (determinant, `slogdet`, trace, sum, norms, rank,
eigenvalues; inverses, eigenvectors and factorizations up to 64 MiB) are written with it.
Numbers go into the metadata (`derived`); matrices and vectors go after the payload
(`derived_objects`), each with its own checksum. Each entry names the quantity and the exact view
it was computed for, `derived_for` records the shape, dtype, class and view of the saved object,
and `derived_engine` the PyCauset build that computed them.

A load takes them over only when all of that matches: the same build (another version may round
differently), the same shape, class and view, and a payload whose hash equals the saved
checksum. Otherwise they are dropped, with a `PyCausetStorageWarning`, and computed again when
asked for. A payload changed by another program can therefore never serve an old determinant.

## The checksum and `verify=`

Every save writes `payload_checksum`, a 64-bit hash of the payload bytes. The header slots and
the metadata have CRCs that every load checks; the payload, which can be tens of gigabytes, is
checked only when you ask:

```python
A = pc.matrix(np.arange(16.0).reshape(4, 4))
pc.save(A, d / "A.pycauset")

with open(d / "A.pycauset", "r+b") as f:        # flip one bit of the payload
    f.seek(4096 + 8)
    byte = f.read(1)
    f.seek(4096 + 8)
    f.write(bytes([byte[0] ^ 1]))

try:
    pc.load(d / "A.pycauset", verify=True)
except ValueError as e:
    print(str(e).split(" (")[0])
# invalid file: the payload of ... does not match its checksum

B = pc.load(d / "A.pycauset")                   # verify=False (the default): opens as it is
print(B[0, 1] == 1.0)                           # False: the flipped bit
```

`verify=True` reads the payload once, sequentially; pages that fit in RAM stay cached for what
follows. Use it for files that crossed a network, a USB stick or a backup. `verify=False` opens
a file in constant time, which is what you want for a 60 GB causal matrix of which you read a
part. The exception is a file that carries derived values: its payload is read once anyway, to
confirm that the saved results still belong to these values. A file without a checksum (hand-edited metadata) fails `verify=True` and opens with
`verify=False`.

## Reading a file lazily: memory mapping

`pc.load` does not read the payload. It checks the header and metadata, then maps the payload
copy-on-write: the operating system reads pages from disk when an operation touches them, and
evicts clean pages when memory is needed. That is why loading a 62.5 GB causal matrix on a 32 GB
machine works, and why its first scan runs at the disk's speed while later ones may be faster
(the part kept in memory; [[guides/Storage and Memory|Storage and Memory]]).

Writing into a loaded object writes into private copies of the touched pages, never into the
file. The file changes only when you save over it, and that save replaces it whole.

## Crash safety and the files you will see

| File | What it is |
|---|---|
| `name.pycauset` | a saved snapshot, written only by `pc.save` |
| `.name.pycauset.<random>.part` (hidden, next to the target) | a save in progress. The finished file is renamed over the target in one step; a killed save can leave one behind, and it can be deleted |
| `name.pycauset.blocks.<token>/` | the blocks of a saved block matrix; copy it with the file |
| `<kind>_<pid>_<n>.pycauset-tmp` in the backing directory | the storage of a large working matrix, not a snapshot; deleted with its object (Storage and Memory) |

A save writes the whole new file (payload, derived values, metadata, header), flushes it to the
disk, renames it over the target and flushes the directory. A reader sees the old file or the new
one, never a mixture, also after a power loss. Saving to a path that an object was loaded from is
safe: the object keeps its mapping of the old file.

## Versions and other formats

The format version is 1, and files are little-endian. PyCauset is pre-alpha: a future release may
change the format without reading old files. Derived values are build-specific by design (above).
For exchange with other tools, NumPy's `.npy` and `.npz` carry the values alone:
`pc.convert_file("A.pycauset", "A.npy")` and back
([[guides/Saving and Loading Data|Saving and Loading Data]]).

```python
# A causal set is not an array (convert_file to .npy raises TypeError): write its causal matrix
pc.save_npy(pc.load(d / "c.pycauset").C, d / "C.npy")
print(np.load(d / "C.npy").dtype, np.load(d / "C.npy").shape)        # bool (1000, 1000)
```

## See also

- [[guides/Saving and Loading Data|Saving and Loading Data]]: `save`, `load`, NumPy files
- [[guides/Storage and Memory|Storage and Memory]]: RAM, temporary files, bigger than RAM
- [[internals/PyCauset Container Format|PyCauset Container Format]]: the byte layout
- [[internals/Storage Semantics|Storage Semantics]]: snapshot rules for contributors
- [[docs/functions/pycauset.save.md|pycauset.save]], [[docs/functions/pycauset.load.md|pycauset.load]], [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]
- [[guides/Matrix Guide|Matrix Guide]]: the structure classes a file records
