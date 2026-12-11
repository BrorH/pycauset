# Structured Operation Tables

What `+`, `*` and `.dot` return when both operands are structured matrices, for `float64`
operands. Rows are the left operand, columns the right one. The abbreviations are `Dense`
([`DenseMatrix`](../docs/classes/matrix/pycauset.DenseMatrix.md)), `Tri`
([`TriangularMatrix`](../docs/classes/matrix/pycauset.TriangularMatrix.md), an upper triangle),
`Sym` ([`SymmetricMatrix`](../docs/classes/matrix/pycauset.SymmetricMatrix.md)), `Anti`
([`AntiSymmetricMatrix`](../docs/classes/matrix/pycauset.AntiSymmetricMatrix.md)), `Diag`
([`DiagonalMatrix`](../docs/classes/matrix/pycauset.DiagonalMatrix.md)) and `Ident`
([`IdentityMatrix`](../docs/classes/matrix/pycauset.IdentityMatrix.md)). The rule behind the
tables is in the [[guides/Matrix Guide|Matrix Guide]]: an operation keeps the structure its
result has by construction, and is dense otherwise.

**`A + B`** (and `A - B`)

| | Dense | Tri | Sym | Anti | Diag | Ident |
|---|---|---|---|---|---|---|
| **Dense** | Dense | Dense | Dense | Dense | Dense | Dense |
| **Tri** | Dense | Tri | Dense | Dense | Tri | Tri |
| **Sym** | Dense | Dense | Sym | Dense | Sym | Sym |
| **Anti** | Dense | Dense | Dense | Anti | Dense | Dense |
| **Diag** | Dense | Tri | Sym | Dense | Diag | Diag |
| **Ident** | Dense | Tri | Sym | Dense | Diag | Ident |

**`A * B`** (element-wise: a zero in either operand is a zero of the result)

| | Dense | Tri | Sym | Anti | Diag | Ident |
|---|---|---|---|---|---|---|
| **Dense** | Dense | Tri | Dense | Dense | Diag | Diag |
| **Tri** | Tri | Tri | Tri | Tri | Diag | Diag |
| **Sym** | Dense | Tri | Sym | Anti | Diag | Diag |
| **Anti** | Dense | Tri | Anti | Sym | Diag | Diag |
| **Diag** | Diag | Diag | Diag | Diag | Diag | Diag |
| **Ident** | Diag | Diag | Diag | Diag | Diag | Ident |

**`A.dot(B)`**

| | Dense | Tri | Sym | Anti | Diag | Ident |
|---|---|---|---|---|---|---|
| **Dense** | Dense | Dense | Dense | Dense | Dense | Dense |
| **Tri** | Dense | Tri | Dense | Dense | Tri | Tri |
| **Sym** | Dense | Dense | Dense | Dense | Dense | Sym |
| **Anti** | Dense | Dense | Dense | Dense | Dense | Anti |
| **Diag** | Dense | Tri | Dense | Dense | Diag | Diag |
| **Ident** | Dense | Tri | Sym | Anti | Diag | Ident |

## See also

- [[guides/Matrix Guide|Matrix Guide]]
- [[docs/classes/matrix/index.md|Matrix classes]]
