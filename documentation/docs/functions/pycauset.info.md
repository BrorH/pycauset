---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.info

```python
pycauset.info(path)
```

What a `.pycauset` file holds and where it comes from, without loading it.

Reads the file's header and metadata only (no values are read or mapped: instant for a file
of any size).

## Parameters

* **path** (*str or Path*): A file written by [`save`](pycauset.save.md).

## Returns

* **dict**: `kind` (`"matrix"`, `"vector"`, `"block matrix"` or `"causal set"`), `shape`, `dtype`, `structure`, `format` (the file format's revision), `bytes` (the file's size), `created` (local time with its offset from UTC, ISO 8601: `2026-12-22T18:35:05+01:00`), `writer` (the PyCauset version, git commit in a source checkout, platform, machine, Python, NumPy, BLAS and sampler revision that wrote it, the machine's `cores` and `ram` in bytes, and the settings at the save: `memory_limit` in bytes, 0 for none, `lazy` and `threads`), `attrs` (the `attrs=` given to `save`; `{}` without) and `drawn` (where a causal set was drawn, `CausalSet.drawn`; None for anything else). A causal set adds `spacetime` and `representation` (`"points"`, `"points+bits"` or `"bits"`). Nothing in a file names you or your machine: no user or host name, no paths, no place.

## Raises

* **FileNotFoundError**: `path` does not exist.
* **ValueError**: `path` is not a `.pycauset` file, or is damaged.

## Examples

```python
import pycauset as pc

pc.save(pc.identity(3), "eye.pycauset", attrs={"purpose": "example"})
meta = pc.info("eye.pycauset")
assert meta["shape"] == (3, 3) and meta["attrs"] == {"purpose": "example"}
```

## See also

* [[docs/functions/pycauset.save.md|pycauset.save]]: write a .pycauset file (with `attrs=`)
* [[docs/functions/pycauset.load.md|pycauset.load]]: open a .pycauset file
* [[guides/The PyCauset File Format.md|The PyCauset File Format]]
