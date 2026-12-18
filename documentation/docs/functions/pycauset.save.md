---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.save

```python
pycauset.save(obj, path, *, keep_matrix=False, attrs=None)
```

Save a matrix, vector, block matrix or causal set to a `.pycauset` file.

The file is a snapshot: the values (the engine writes the storage straight into the
container), the class, dtype and view (its factor, transpose and conjugation; a closure
view such as `C - C.T` or a slice is saved as its values, of its class), and the derived
values computed so far (cached eigenvalues, inverses, extremes: they are not recomputed
after `load`). A lazy result is
saved with its values computed. The write is atomic: the file is replaced only once
complete, and a later change to the object does not change the file.

## Parameters

* **obj** (*matrix, vector, BlockMatrix or CausalSet*): The object to save.
* **path** (*str or Path*): The file. Missing directories on the way to it are created (NumPy's `np.save` raises FileNotFoundError there).
* **keep_matrix** (*bool, optional*): For a causal set of stored points (`st.sprinkle`): also write its causal matrix's bits (built now if they are not), so a load skips building them. Off by default: the file holds the points, the spacetime, the seed and the derived values computed so far (eigenvalues, counts), and the bits take n / (8 d) times the points' bytes (62.5 GB against 32 MB at a million 4D points). No effect for other objects.
* **attrs** (*dict, optional*): Your own metadata, kept in the file and read back by [`info`](pycauset.info.md) (the run's parameters, a description): string keys; values bool, int, float, complex, str, bytes, and lists and dicts of them. Checked before anything is written.

## Notes

Every file also records where it comes from: the PyCauset version that wrote it (and its git
commit in a source checkout), the date, the platform, NumPy, the BLAS and the sampler's
revision ([`info`](pycauset.info.md)).

A block matrix is one file like any other: each block a section of it, kept in its own class
and dtype (never assembled), and `load` gives back the same grid. See
[[internals/Block Matrices.md|Block Matrices]].

## Examples

```python
import pycauset as pc

pc.save(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]), "data.pycauset")
A = pc.matrix(((1.0, 0.0), (0.0, 1.0)))
pc.save(pc.matrix(((A, A), (A, A))), "bm.pycauset")  # one file, a section per block
pc.save(A, "run.pycauset", attrs={"n": 2, "note": "identity test"})
```

## See also

* [[docs/functions/pycauset.load.md|pycauset.load]]: open a .pycauset file
* [[docs/functions/pycauset.info.md|pycauset.info]]: what a file holds, where it comes from and its attrs
* [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]: convert between .pycauset, .npy and .npz
* [[docs/functions/pycauset.save_npy.md|pycauset.save_npy]]: export to a .npy file
* [[docs/functions/pycauset.materialize.md|pycauset.materialize]]: compute a lazy result and store it
* [[guides/Saving and Loading Data.md|Saving and Loading Data]]
* [[guides/The PyCauset File Format.md|The PyCauset File Format]]
