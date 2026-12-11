# How-to recipes

Short answers to "how do I ...?". Each recipe shows the task done in a session you can paste
into Python, with what it prints, says briefly why it works that way, and links onward. The
first block of every page imports what it needs.

For the ideas behind the recipes, read the [[guides/User Guide|User Guide]]; for every
function's full signature, the [[docs/index|API Reference]].

```mermaid
flowchart LR
    Q{What do you have?} --> M[A matrix]
    Q --> S[A causal set]
    Q --> R[A long or large run]
    M --> M1[Build it with a structure]
    M --> M2[Solve, invert, factor]
    M --> M3[Eigenvalues, norms]
    S --> S1[Sprinkle and count]
    S --> S2[Intervals, chains, layers]
    S --> S3[Pauli-Jordan spectrum]
    R --> R1[Bigger than RAM]
    R --> R2[Timing, progress, Ctrl-C]
    R --> R3[Threads, memory, files]
```

## Matrices and linear algebra

- [[guides/howto/Build a Structured Matrix|Build a matrix with a structure]]: symmetric,
  triangular, diagonal, identity, causal.
- [[guides/howto/Choose a dtype|Choose a dtype]]: which element type to use, and how results are
  widened.
- [[guides/howto/Solve a Linear System|Solve a linear system]]: one or many right-hand sides,
  triangular systems, least squares.
- [[guides/howto/Invert or Factor a Matrix|Invert or factor a matrix]]: the inverse, the
  determinant, and the standard factorizations.
- [[guides/howto/Eigenvalues|Get the eigenvalues of a matrix]]: the whole spectrum, or only the
  largest few.
- [[guides/howto/Norms Rank and Reductions|Compute norms, rank and reductions]]: summarize a
  matrix by a number or a vector.

## Causal sets

- [[guides/howto/Sprinkle a Causal Set|Sprinkle a causal set and count its relations]]:
  relations, links, paths, the Myrheim-Meyer dimension.
- [[guides/howto/Intervals Chains and Layers|Compute intervals, chains and layers]]: past,
  future, intervals as causal sets, longest chains, layers.
- [[guides/howto/Pauli-Jordan Spectrum|Compute the Pauli-Jordan spectrum of a large set]]: the
  largest eigenvalues and eigenvectors of the Pauli-Jordan matrix, in 2D and 4D.

## Data in and out

- [[guides/howto/Convert to and from NumPy|Convert to and from NumPy]]: arrays in and out, mixing the two in one
  expression, NumPy files.
- [[guides/howto/Save and Reload|Save and reload, with everything attached]]: causal sets with
  their seed, and matrices with the values computed from them.

## Large and long runs

- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]: matrices stored in a file, and
  very large causal sets.
- [[guides/howto/Time an Operation|Time an operation]]: where the time goes, and how to
  measure it fairly.
- [[guides/howto/Progress and Ctrl-C|Stop a long run]]: watch its progress and interrupt it.
- [[guides/howto/Threads and Memory|Limit memory and threads]]: how much of the machine a
  run may use.

## See also

- [[guides/Quickstart|Quickstart]]
- [[guides/Examples|Examples]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
- [[guides/Causal Sets|Causal Sets]]
- [[guides/Storage and Memory|Storage and Memory]]
