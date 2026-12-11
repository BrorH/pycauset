# Classes

PyCauset's objects are matrices, vectors and causal sets. A matrix's class is its storage
structure (dense, triangular, symmetric, diagonal, ...) and its element type is the `dtype`
attribute, as in NumPy; a causal set wraps a bit-packed triangular matrix with the spacetime it
was sprinkled into.

```mermaid
flowchart TD
    MB["MatrixBase"] --> D["DenseMatrix"]
    MB --> T["TriangularMatrix<br/>(bool: a causal matrix)"]
    MB --> S["SymmetricMatrix"]
    MB --> A["AntiSymmetricMatrix"]
    MB --> H["HermitianMatrix"]
    MB --> K["SkewHermitianMatrix"]
    MB --> G["DiagonalMatrix"]
    MB --> I["IdentityMatrix"]
    VB["VectorBase"] --> DV["DenseVector"]
    VB --> U["UnitVector"]
    CS["CausalSet"] -->|".C, .L"| T
    CS -->|".spacetime"| MD["spacetime.MinkowskiDiamond"]
```

| group | classes |
| :-- | :-- |
| [[docs/classes/matrix/index.md|Matrices]] | `MatrixBase` and its eight structure classes, plus `BlockMatrix` (a grid of matrices) |
| [[docs/classes/vector/index.md|Vectors]] | `VectorBase`, `DenseVector`, `UnitVector` |
| [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]] | A causal set: its causal matrix, spacetime and seed |
| [[docs/classes/spacetime/pycauset.spacetime.md|Spacetime]] | `MinkowskiDiamond`, the region causal sets are sprinkled into |
| [[docs/classes/core/index.md|Core]] | Storage behaviour shared by all objects, `StaleThunkError` |
| [[docs/classes/core/pycauset.PyCausetWarning.md|Warnings]] | `PyCausetWarning` and its subclasses |

## See also

* [[docs/index.md|API Reference]]: every function and class by topic
* [[guides/Matrix Guide.md|Matrix Guide]]: how to pick a structure class
* [[guides/Vector Guide.md|Vector Guide]]
