# pycauset.min

```python
pycauset.min(a)      # also A.min(); np.min(A) calls it
```

NumPy's `min`: the smallest element of a matrix or vector, with the same rules as
[[docs/functions/pycauset.max.md|pycauset.max]] (exact for every dtype, nan if any element is nan,
implicit zeros count, empty input raises `ValueError`, only `axis=None`).

## Example

```python
import pycauset as pc

C = pc.causal_matrix(4)
assert pc.min(C) == False    # the zeros below the diagonal
```

## See also

* [[docs/functions/pycauset.max.md|pycauset.max]]
