---
title: PyCauset
---

<div class="pycauset-hero" markdown>

<div class="pycauset-hero__logos">

<img class="pycauset-hero__logo" src="docs/assets/logo/logo.png" alt="PyCauset logo">

<img class="pycauset-hero__text" src="docs/assets/logo/logo-text-colour.png" alt="PyCauset">

</div>

<h1 class="visually-hidden">PyCauset</h1>

**NumPy for causal sets: a matrix engine for numerical causal set theory**

[Get started](guides/index.md){ .md-button .md-button--primary }
[API reference](docs/index.md){ .md-button }

</div>

## Welcome to PyCauset

Causal set theory runs on large matrices: a causal set of $N$ elements has an
$N \times N$ causal matrix, and its physics is linear algebra on it (powers, closures,
propagators, spectra). PyCauset is that linear algebra with [NumPy](https://numpy.org/)'s
interface and results, built for these matrices: causal matrices stored one bit per element,
classes that know their structure (triangular, symmetric, diagonal, ...), and storage that
moves to disk when RAM runs out. Small matrices behave like NumPy arrays; large ones are
limited by disk and time. See the [philosophy](project/Philosophy.md) page.

For causal sets, this release has: sprinkling into the Minkowski diamond of any dimension; the
order methods (links, chains, layers, intervals, the Myrheim-Meyer dimension); causal sets built
from a causal matrix; the Pauli-Jordan matrix, and its largest eigenpairs computed out of core,
for sets larger than RAM; and plots (Hasse diagrams, embeddings, causal-matrix heatmaps). See
[[guides/Causal Sets|Causal Sets]], [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]] and
[[guides/Visualization|Visualization]]. Fields and actions on causal sets are not part of this
release.

## Documentation

<div class="grid cards" markdown>

-   :material-compass-rose: **Guides**

    ---

    Practical tutorials and conceptual explanations.

    - [[guides/Installation|Installation]]
    - [[guides/Quickstart|Quickstart]]
    - [[guides/User Guide|User Guide]]
    - [[guides/Causal Sets|Causal Sets]]
    - [[guides/Pauli-Jordan|The Pauli-Jordan Matrix]]
    - [[guides/Linear Algebra Operations|Linear Algebra]]
    - [[guides/Performance Guide|Performance]]
    - [[guides/Storage and Memory|Storage]]

-   :material-code-braces: **API Reference**

    ---

    Detailed documentation of classes and functions.

    - [[docs/classes/index|Classes]]: matrix and vector classes by structure
    - [[docs/functions/index|Functions]]: `matmul`, `solve`, `eigh`, and more

-   :material-brain: **Internals**

    ---

    Deep dive into the C++ core and the design philosophy.

    - [[project/Philosophy|Philosophy]]
    - [[internals/Compute Architecture|Compute Architecture]]
    - [[internals/Memory and Data|Memory & Data]]
    - [[internals/Algorithms|Algorithms]]

</div>

## Citation

If you use PyCauset in your research, please cite the repository:
[https://github.com/BrorH/pycauset](https://github.com/BrorH/pycauset)
