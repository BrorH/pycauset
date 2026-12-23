---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.load

```python
pycauset.load(path, *, verify=False)
```

Open a `.pycauset` file: the matrix, vector, block matrix or causal set saved in it.

The values are memory-mapped copy-on-write from the file, and the file is never changed:
writing into the loaded object changes the object, not the file (save it to keep the
change). The pages written that way are held in RAM (or swap), outside the memory reserve and
the backing directory: to modify a loaded matrix larger than the free RAM, `pc.load(p).copy()`
first (the copy is placed as a new object is, in a file if need be). Derived values saved
with the file come back with it. The first use of one checks the values it was computed
from against the checksum `save` wrote (one read of the payload, then none: load itself reads
none of it); a file whose values changed warns there and recomputes. The values themselves are checked only with `verify=True`: a file changed or damaged
since (one flipped bit) then raises instead of loading as another matrix. Off by default: a
load maps the file in a few milliseconds whatever its size, and the check is one full read (n =
100,000 causal set: 0.33 s against 3 ms; NumPy's `.npy` files carry
no checksum).

Leave the file in place while the loaded object lives: deleting it, or replacing it with
`save` (one step), is safe, but truncating it or rewriting it in place from another program
ends the process with a bus error (SIGBUS) at the next read, as for any memory-mapped file
(`np.load(mmap_mode="r")`).

## Parameters

* **path** (*str or Path*): The file.
* **verify** (*bool*): Check the values against their checksum: one sequential read of the whole payload (pages that fit in RAM stay cached for what follows). `False` (the default) skips it and opens the file in O(1) time; a damaged payload then loads as it is.

## Returns

* **matrix, vector, BlockMatrix or CausalSet**: The saved object, of the saved class and dtype, its values and its view (a closure view or a slice comes back as its values, with factor 1 and not transposed).

## Raises

* **ValueError**: The file is not a valid `.pycauset` container, or (`verify=True`) its payload does not match its checksum, or it has none (written by an earlier build).
* **FileNotFoundError, IsADirectoryError**: No such file; `path` is a directory.
* **TypeError**: `verify` is not a bool.

## Notes

A block matrix's children are read from the directory its manifest names; a missing child,
or one whose payload id is not the pinned one, raises (snapshots are never mixed). `verify`
applies to every child.

## Examples

```python
import pycauset as pc

pc.save(pc.matrix(((1.0, 2.0), (3.0, 4.0))), "A.pycauset")
A2 = pc.load("A.pycauset")
assert A2.shape == (2, 2)
A3 = pc.load("A.pycauset", verify=False)  # O(1): the payload is not read
```

## See also

* [[docs/functions/pycauset.save.md|pycauset.save]]: write a .pycauset file
* [[docs/functions/pycauset.load_npy.md|pycauset.load_npy]]: import a .npy file
* [[docs/functions/pycauset.load_npz.md|pycauset.load_npz]]: import an array of a .npz archive
* [[docs/functions/pycauset.convert_file.md|pycauset.convert_file]]: convert between .pycauset, .npy and .npz
* [[guides/Saving and Loading Data.md|Saving and Loading Data]]
* [[guides/The PyCauset File Format.md|The PyCauset File Format]]
