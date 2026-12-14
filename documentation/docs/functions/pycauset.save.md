---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.save

```python
pycauset.save(obj, path, *, keep_matrix=False)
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

## Notes

A block matrix writes a small container and a sibling directory of child files,
`<name>.blocks.<token>/` (a new one per save, named in the container's manifest; the previous
one is deleted after the container is replaced). The manifest pins each child's payload id,
and `load` checks the pins. Thunk blocks are evaluated block by block (never densified), and a
save raises if a captured input changed since. See [[internals/Block Matrices.md|Block Matrices]].

## Examples

```python
import pycauset as pc

pc.save(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]), "data.pycauset")
A = pc.matrix(((1.0, 0.0), (0.0, 1.0)))
pc.save(pc.matrix(((A, A), (A, A))), "bm.pycauset")  # and bm.pycauset.blocks.<token>/
```

## See also

* [[docs/functions/pycauset.load.md|pycauset.load]]: open a .pycauset file
* [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]: convert between .pycauset, .npy and .npz
* [[docs/functions/pycauset.save_npy.md|pycauset.save_npy]]: export to a .npy file
* [[docs/functions/pycauset.materialize.md|pycauset.materialize]]: compute a lazy result and store it
* [[guides/Saving and Loading Data.md|Saving and Loading Data]]
* [[guides/The PyCauset File Format.md|The PyCauset File Format]]
