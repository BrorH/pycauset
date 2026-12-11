# Guides

The guides teach PyCauset by task. If you are new, read the [[guides/Quickstart|Quickstart]]
(ten minutes) and then the [[guides/User Guide|User Guide]] (how the library thinks, in one
read). After that, pick by what you want to do.

```mermaid
flowchart LR
    Q[Quickstart] --> U[User Guide]
    U --> M[Matrices and dtypes]
    U --> L[Linear algebra]
    U --> C[Causal sets]
    U --> S[Storage and laziness]
    M --> H[How-to recipes]
    L --> H
    C --> H
    S --> H
```

## I want to...

| ...do this | read |
|---|---|
| install PyCauset, or build it from source | [[guides/Installation|Installation]] |
| see what it can do in ten minutes | [[guides/Quickstart|Quickstart]] |
| understand the model: classes, dtypes, views, laziness, storage | [[guides/User Guide|User Guide]] |
| find a short recipe for one task | [[guides/howto/index|How-to recipes]] |
| sprinkle a causal set and read its order | [[guides/Causal Sets|Causal Sets]], [[guides/Analyzing a Causal Set|Analyzing a Causal Set]] |
| compute the Pauli-Jordan matrix and its spectrum | [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]] |
| plot a causal set | [[guides/Visualization|Visualization]] |
| pick a matrix class or a dtype | [[guides/Matrix Guide|Matrix Guide]], [[guides/Vector Guide|Vector Guide]] |
| solve, factor, invert, find eigenvalues | [[guides/Linear Algebra Operations|Linear Algebra Operations]] |
| know why a result is `int16` and not `int8` | [[guides/Value Bounds|Value Bounds]] |
| work with a rectangular matrix | [[guides/NxM Support|NxM Support]] |
| move data between PyCauset and NumPy | [[guides/Numpy Integration|NumPy Integration]] |
| know where PyCauset and NumPy differ | [[guides/Differences from NumPy|Differences from NumPy]] |
| understand why a save or a print takes the time | [[guides/Lazy Evaluation|Lazy Evaluation]] |
| work with a matrix bigger than RAM | [[guides/Storage and Memory|Storage and Memory]] |
| save, load and convert files | [[guides/Saving and Loading Data|Saving and Loading Data]], [[guides/The PyCauset File Format|The PyCauset File Format]] |
| make a large run faster, or control threads and memory | [[guides/Performance Guide|Performance Guide]], [[guides/Advanced Usage|Advanced Usage]] |
| see longer worked examples | [[guides/Examples|Examples]] |

## Start here

- **[[guides/Installation|Installation]]**: pip, or a source build.
- **[[guides/Quickstart|Quickstart]]**: matrices, a causal set, a lazy product and a file, in
  ten minutes.
- **[[guides/User Guide|User Guide]]**: objects, structure classes, dtypes, views, laziness
  and storage.
- **[[guides/howto/index|How-to recipes]]**: one task per page, with the code and its output.
- **[[guides/Examples|Examples]]**: longer worked examples.

## Causal sets

- **[[guides/Causal Sets|Causal Sets]]**: what a causal set is, sprinkling into the Minkowski
  diamond, synthetic orders.
- **[[guides/Analyzing a Causal Set|Analyzing a Causal Set]]**: links, chains, layers,
  intervals, the Myrheim-Meyer dimension.
- **[[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]**: iΔ, its spectrum, and its largest
  eigenvalues for sets larger than RAM.
- **[[guides/Visualization|Visualization]]**: embeddings, Hasse diagrams, causal-matrix
  heatmaps.

## The matrix engine

- **[[guides/Matrix Guide|Matrix Guide]]**: the structure classes, dtypes and views.
- **[[guides/Vector Guide|Vector Guide]]**: vectors and vector arithmetic.
- **[[guides/Linear Algebra Operations|Linear Algebra Operations]]**: products, solving,
  factorisations, eigenproblems, norms.
- **[[guides/NxM Support|NxM Support]]**: what works on rectangular matrices.
- **[[guides/Value Bounds|Value Bounds]]**: integer results that never wrap.
- **[[guides/Differences from NumPy|Differences from NumPy]]**: every deliberate difference,
  and what NumPy has that PyCauset does not yet.
- **[[guides/Numpy Integration|NumPy Integration]]**: conversion, mixing, and the export guard.

## Data, memory and speed

- **[[guides/Lazy Evaluation|Lazy Evaluation]]**: what is computed when, and where the time
  goes.
- **[[guides/Storage and Memory|Storage and Memory]]**: RAM and file-backed storage, the
  threshold, the reserve, matrices bigger than RAM.
- **[[guides/Saving and Loading Data|Saving and Loading Data]]**: `.pycauset`, `.npy` and
  `.npz` files.
- **[[guides/The PyCauset File Format|The PyCauset File Format]]**: what a `.pycauset` file
  holds and how its metadata travels.
- **[[guides/Performance Guide|Performance Guide]]**: what is fast, and how to keep it so.
- **[[guides/Advanced Usage|Advanced Usage]]**: threads, memory settings, storage location,
  I/O traces.

## When you need exact details

- [[docs/index|API Reference]]: every public function and class, grouped by topic.
- [[internals/index|Internals]]: how the engine works, for contributors.
- [[project/Philosophy|Philosophy]]: the design principles behind the choices above.
