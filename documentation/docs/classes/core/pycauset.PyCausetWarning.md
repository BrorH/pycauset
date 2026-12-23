# pycauset.PyCausetWarning

```python
class pycauset.PyCausetWarning(UserWarning)
```

The base class of every warning PyCauset issues, so its warnings can be filtered without
filtering every `UserWarning`. A warning points at your line, not at PyCauset's internals.

## Hierarchy

*   **PyCausetWarning**: the base; also issued itself, for example when `pc.causet(C)` drops set
    diagonal entries (PyCauset uses the strict relation), or when an eigenvalue function with
    `k` (and `eigvals_arnoldi`) is given float16 / float32 / complex64 input and no `tol`: it is
    solved in single precision, and the warning names `dtype="float64"` for double
    ([[guides/Linear Algebra Operations#Dtypes and precision|Dtypes and precision]]).
    *   **PyCausetDTypeWarning**: a result dtype or a cast you should know about: `float32`
        (or `complex_float32`) with a double-precision type stays single precision, a NumPy array assigned into a matrix of another dtype is
        cast ([[guides/Differences from NumPy|Differences from NumPy]]).
    *   **PyCausetOverflowRiskWarning**: a cast that can lose values, such as float to integer
        in an assignment.
    *   **PyCausetPerformanceWarning**: a slow or reduced path, such as a plot that draws a
        random subset of a large causal set.
    *   **PyCausetLinAlgWarning**: a linear-algebra result that may be inaccurate, as SciPy's
        `LinAlgWarning`: the square root (`pc.sqrtm`) of a singular matrix.
    *   **PyCausetStorageWarning**: files and memory, such as objects left in an old directory
        after `pc.set_backing_dir`, or saved derived values (determinant, norms) dropped at their first use after `pc.load` because the file's payload changed after it was saved.

All six are attributes of `pycauset` (`pc.PyCausetDTypeWarning`).

## Filtering

```python
import warnings

import numpy as np
import pycauset as pc

x32 = pc.matrix(np.ones((2, 2), dtype=np.float32))
with warnings.catch_warnings():
    warnings.simplefilter("ignore", pc.PyCausetDTypeWarning)   # one category
    assert (x32 + pc.matrix(np.ones((2, 2)))).dtype == "float32"   # no warning

with warnings.catch_warnings():
    warnings.simplefilter("error", pc.PyCausetWarning)        # every PyCauset warning raises
    try:
        pc.causet([ [1, 1], [0, 0] ])                           # a set diagonal entry
    except pc.PyCausetWarning as w:
        print(w)
```

## See also

*   [[guides/Differences from NumPy|Differences from NumPy]]
*   [[guides/Storage and Memory.md|Storage and Memory]]
*   [[docs/index.md|API Reference]]: warnings and errors
