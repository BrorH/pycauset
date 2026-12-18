---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.arange

```python
pycauset.arange(start, stop=None, step=None, *, dtype=None)
```

NumPy's `arange`: evenly spaced values in [start, stop), as a `DenseVector`.

NumPy's dtype (the promotion of the arguments' dtypes: Python ints int64, floats float64) and
NumPy's values: the length is ceil((stop - start) / step), element i is `first + i * delta`
computed in the dtype, where `first = start` and `delta` is the difference of the first two
values in the dtype (integers wrap, as NumPy's).

## Parameters

* **start** (*number*): The first value; with no `stop`, the end (and the start is 0).
* **stop** (*number or None*): The end (not included).
* **step** (*number or None*): The spacing (default 1).
* **dtype** (*str, type or None*): The element type.

## Returns

* **DenseVector**: Of the dtype.

## Raises

* **ZeroDivisionError**: `step` is 0.
* **TypeError**: A bool result of more than two elements (NumPy's message).

## Examples

```python
import pycauset as pc

print(pc.arange(5))           # [0 1 2 3 4]
print(pc.arange(1, 2, 0.25))  # [1.   1.25 1.5  1.75]
```

## See also

* [[docs/functions/pycauset.linspace.md|pycauset.linspace]]: a number of evenly spaced values
