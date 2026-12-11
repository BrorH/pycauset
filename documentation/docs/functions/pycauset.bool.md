# pycauset.bool

```python
pycauset.bool
```

The `"bool"` dtype token, usable anywhere a dtype is accepted; `pc.bool_` and `pc.bit` are the
same token. A bool matrix or vector stores one bit per element (a `SymmetricMatrix` or
`DiagonalMatrix` one byte), so a causal matrix of n elements takes n^2 / 16 bytes.

```python
import pycauset as pc

m = pc.matrix(((True, False), (False, True)), dtype=pc.bool)
print(m.dtype)                       # bool
print(m)
# [ [1 0]
#   [0 1]]
print(pc.zeros((3, 3), dtype=pc.bit).dtype == "bool")   # True
```

Equivalent to passing `dtype="bool"`.

## See also

* [[docs/functions/pycauset.matrix.md|pycauset.matrix]]
* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: the bit-packed triangle of a causal set
* [[docs/functions/pycauset.set_bool_print.md|pycauset.set_bool_print]]: how bool matrices print
* [[docs/classes/matrix/index.md|Matrix classes]]: every dtype token
* [[internals/DType System.md|DType System]]
