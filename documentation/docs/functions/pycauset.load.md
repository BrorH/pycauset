<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.load

```python
pycauset.load(path)
```

Open a `.pycauset` file: the matrix, vector, block matrix or causal set saved in it.

The values are memory-mapped copy-on-write from the file, so loading is O(1) and the file is
never changed: writing into the loaded object changes the object, not the file (save it to
keep the change). Derived values saved with the file come back with it.

## Parameters

* **path** (*str or Path*): The file.

## Returns

* **matrix, vector, BlockMatrix or CausalSet**: The saved object, of the saved class, dtype and view.

## Notes

A block matrix's children are read from the directory its manifest names; a missing child,
or one whose payload id is not the pinned one, raises (snapshots are never mixed).

## Examples

```python
import pycauset as pc

pc.save(pc.matrix(((1.0, 2.0), (3.0, 4.0))), "A.pycauset")
A2 = pc.load("A.pycauset")
assert A2.shape == (2, 2)
```

## See also

* [[docs/functions/pycauset.save.md|pycauset.save]]: write a file
* [[guides/Storage and Memory.md|Storage and Memory]]
