# How-to recipes

Short answers to specific questions. Each recipe states the task, gives code you can paste and
run (the output is shown in comments, from a real run), explains in one paragraph why it works the
way it does, and links onward. Every page starts from `import pycauset as pc` and stands alone.

For the ideas behind the recipes, read the [[guides/User Guide|User Guide]] first; for every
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
  triangular, diagonal, identity, causal; what operations keep.
- [[guides/howto/Choose a dtype|Choose a dtype]]: the dtypes, the two tiers, integers that never
  wrap, single precision that stays single.
- [[guides/howto/Solve a Linear System|Solve a linear system]]: `solve`, triangular systems,
  least squares; counting chains with `I - C`.
- [[guides/howto/Invert or Factor a Matrix|Invert or factor a matrix]]: `inv`, `det`, `slogdet`,
  `pinv`, LU, QR, Cholesky, SVD.
- [[guides/howto/Eigenvalues|Get the eigenvalues of a matrix]]: the whole spectrum, or the top
  k of a matrix of any size.
- [[guides/howto/Norms Rank and Reductions|Compute norms, rank and reductions]]: `norm`,
  `matrix_rank`, `cond`, `sum`, `trace`, `max`, `min`.

## Causal sets

- [[guides/howto/Sprinkle a Causal Set|Sprinkle a causal set and count its relations]]:
  relations, links, paths, the Myrheim-Meyer dimension.
- [[guides/howto/Intervals Chains and Layers|Compute intervals, chains and layers]]: past,
  future, intervals as causal sets, longest chains, layers.
- [[guides/howto/Pauli-Jordan Spectrum|Compute the Pauli-Jordan spectrum of a large set]]: the
  top eigenvalues and eigenvectors of iΔ, in 2D and 4D.

## Data in and out

- [[guides/howto/Convert to and from NumPy|Convert to and from NumPy]]: import, export, mixing
  the two, `.npy` and `.npz` files.
- [[guides/howto/Save and Reload|Save and reload, with everything attached]]: causal sets with
  their seed, matrices with their derived values, checksums.

## Large and long runs

- [[guides/howto/Bigger than RAM|Work with a matrix bigger than RAM]]: file-backed matrices, the
  10^6-element causal set.
- [[guides/howto/Time an Operation|Time an operation under lazy evaluation]]: where the time
  goes, and how to measure it fairly.
- [[guides/howto/Progress and Ctrl-C|Stop a long computation and see its progress]]: the
  progress line, `KeyboardInterrupt`, what cannot be stopped mid-routine.
- [[guides/howto/Threads and Memory|Control threads and memory]]: the thread budget, the memory
  threshold, reserve and pool, the backing directory, IO traces.

## See also

- [[guides/Quickstart|Quickstart]]
- [[guides/Examples|Examples]]
- [[guides/Linear Algebra Operations|Linear Algebra Operations]]
- [[guides/Causal Sets|Causal Sets]]
- [[guides/Storage and Memory|Storage and Memory]]
