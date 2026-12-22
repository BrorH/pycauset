# Pycauset Philosophy & Design Principles

PyCauset is for causal sets big enough that $O(N^2)$ storage is the bottleneck. A few mantras guide every decision:


## Core Mantras

### Build for Scale
* We assume every matrix *might* be 10TB, meaning we design for the worst case (disk-backed, out-of-core) first, then optimize the best case (RAM-only) second. Where NumPy runs out of memory for a 200 GB array, PyCauset keeps the matrix in a file and works on it (operations that need it whole in RAM, such as a full eigendecomposition, are the exception; the top-k eigenpairs are the route past RAM).

### Be Lazy
*   Never compute what you can describe. For example, multiplying a float matrix by a scalar (`A * 3.5`) is just a metadata update, taking $O(1)$ time and 0 bytes. This holds whenever the result keeps the stored dtype (a float factor on a float matrix, an integer factor whose products fit the integer dtype); a factor that changes the dtype (`3.5 * A` of an int32 matrix, `1j * A` of a real one) is computed, since the result's dtype still follows NumPy's rules.
*   Never write to disk what you can keep in RAM. A matrix lives in RAM while it fits the memory budget (the free RAM less the reserve, within the memory limit if one is set) when it is made; only `save` writes a file the user keeps.

### Numpy Compatibility, C++ Engine
*   The API should feel like home to numpy-users and be intimately compatible. The engine is pure C++ optimized for our specific storage formats and causal set operations. In RAM, every operation on the main dtypes (bool, signed integers, float32 / float64, complex64 / complex128) aims at 0.9x NumPy's speed or better over its structures and views; what matters most is the absolute time of the causal-set workloads (seconds, not microseconds).

### Anti-Promotion 
*   Data types must remain as small as possible.

### Fun and Easy
*  PyCauset should be intuitive and fun to use. Users should be able to get started with a few lines of code, and the API should be easy to learn and remember.


---
