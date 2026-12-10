# Linux Test Notes

## 2026-12-08: `eigvalsh` on a causal matrix, n=10,000

### Observation

A causal matrix of size `n=10000` was created, then the following calculation was run:

```python
iD = 0.5j * (C - C.T)
w = pc.eigvalsh(iD)
```

The calculation took much longer than expected. `Ctrl+C` did not stop it; the process had to be killed through the system monitor. No elapsed time, peak memory, CPU utilization, traceback, or completed result was recorded. This is a user-reported observation, not yet a controlled benchmark or a diagnosis of the cause.

### Machine and runtime

- OS: Ubuntu 24.04.5 LTS, Linux kernel `6.8.0-142-generic`, x86_64
- CPU: 11th Gen Intel Core i7-1165G7 @ 2.80 GHz; 4 cores / 8 logical CPUs; reported max frequency 4.7 GHz
- RAM: 15 GiB total; at the time specs were collected, 7.6 GiB available
- Swap: 2.0 GiB total; 264 MiB in use at the time specs were collected
- Storage: `/home/bror/Documents/pycauset` is on `/dev/nvme0n1p5`; 422 GiB total, 224 GiB available at the time specs were collected
- Python: 3.12.3 in the repository `.venv`
- PyCauset: 0.6.2.dev79
- NumPy: 2.5.5

The memory, swap, and disk figures above are snapshots collected after the report, not measurements during the eigensolver run.

## 2026-12-08: printing a vector shows no values

### Observation

`w = pc.eigvalsh(iD)` on a 100 x 100 causal matrix, then `print(w)`, printed only
`<DenseVector shape=(100,) dtype=float64 transposed=False>`. NumPy prints the values; the expectation was a readable listing of them.

### Reproduced (PyCauset 0.6.2.dev79, NumPy 2.5.5, Python 3.12.3)

```python
v = pc.eigvalsh(pc.matrix(np.diag([1., 2., 3.])))
print(v)             # <DenseVector shape=(3,) dtype=float64 transposed=False>
np.asarray(v)        # [1. 2. 3.]
pc.to_numpy(v)       # [1. 2. 3.]
list(v)              # [1.0, 2.0, 3.0]
```

`__str__` simply calls `__repr__` (`__repr__` / `__str__` of the vector class in src/bindings/bind_vector.cpp). The matrix `repr` is a shape-only summary as well. The summary form is asserted by tests: tests/engine/test_interop.py (`test_vector_indexing_and_repr`, `test_transposed_vector_repr_and_str`), tests/engine/test_api_surface.py (matrix repr), and tests/blockmatrix (repr must not trigger a lazy computation or a read).

### Status

Not changed; recorded only. Whether `print` / `str` should show values (for example the first and last few, as NumPy does past 1000 elements) while `repr` stays a cheap summary is a product decision. Workaround: `print(np.asarray(w))`.

## 2026-12-08: dtype warning on `0.5j * (C - C.T)`

### Observation

Building the Pauli-Jordan matrix from a causal matrix, `iD = 0.5j * (C - C.T)`, printed:

```
sys:1: PyCausetDTypeWarning: pycauset subtract: bit operands are counted in an integer dtype (NumPy keeps bool, where True + True is True).
```

### Maintainer's position

The warning is not useful to anyone, and overly verbose warnings like it must go. This is a request to remove it; nothing was changed or verified in code.

### Pointers (from reading, not tested)

The message text is built in `maybe_warn_bit_promotes_to_int32` in src/bindings/numpy_import.hpp, called from the matrix, vector and `matrix_power` bindings. tests/engine/test_warnings.py and tests/engine/test_regressions.py assert it, and README.md, Quickstart.md, Differences from NumPy.md and Warnings & Exceptions.md describe it. VERIFY row 10 already asks whether the library should warn on its own headline operations.

## 2026-12-08: no Pauli-Jordan function

### Observation

The docs offer no function that builds the Pauli-Jordan matrix from a causal matrix; the user had to write `iD = 0.5j * (C - C.T)` by hand. There should be such a function.

### Maintainer's position

A named function taking a causal matrix and returning the Pauli-Jordan matrix is wanted. Its name and return value are still to be decided (review/NEXT.md section 5 already lists "the named Pauli-Jordan function" as an open question for the maintainer). Recorded only; nothing was checked or implemented.

## 2026-12-08: documentation search does not jump to a function's page

### Observation

In the API documentation and guides, searching for a function name (the example was `eig_skew`) and pressing Enter should open that function's page directly. Today the user has to scroll a list of pages that merely mention the name.

### Maintainer's position

An exact function name should go straight to its API page. Recorded only; the docs site search was not inspected or tested, and no cause is known.

## 2026-12-08: top-k eigen calls are real-only, and the eig API is too complicated

### Observation

`pc.eigvals_skew(iD, 5)` on `iD = 0.5j * (C - C.T)` (complex, Hermitian) raised `TypeError: eigvals_skew: real matrices only (bool, integer, float); got complex_float64`. Reproduced: `eig_skew` and `eigvals_arnoldi` refuse a complex matrix the same way, and wrapping it in `pc.hermitian(...)` changes nothing (the check is on the dtype, not the structure). `pc.eigvalsh(iD)` works, but computes all n eigenvalues.

Workaround that was checked on n=100: take the top-k of the real skew-symmetric `A = 0.5 * (C - C.T)` with `pc.eig_skew(A, k)`, then multiply the eigenvalues by 1j. They match NumPy's `eigvalsh` and the eigenvector residuals are about 3e-14.

### Maintainer's position

- Top-k must work for basically any matrix, not only real skew-symmetric ones.
- The current eigen API is too complicated for an average user: they should not need to know about Arnoldi versus the skew solver. `pc.eig(M, k=10)` should give the top 10 eigenvalues and eigenvectors of an arbitrary `M`, and the same for `pc.eigvals` and `pc.eigvecs`. PyCauset picks the right computation from the matrix type and content.
- Likewise `pc.eig` versus `pc.eigh`: calling `pc.eigh` stays fine, but when a Hermitian matrix is passed to `pc.eig`, it should recognise that (metadata and similar, where it can be known) and use the best eigen-solver. Where PyCauset cannot know, the user who knows the matrix is Hermitian calls `pc.eigh`; the library does not have to hold their hand there.

Recorded only; no design or code yet. Note the project rule that guesses may inform but never decide (CLAUDE.md, review/README.md rule 12), so any recognition of Hermitian input must be exact or by structure, not a sampled guess.

## 2026-12-08: printing vectors and matrices from `eigh` shows no values

### Observation

`pc.eigh(iD)` returns `(w, V)` and printing it shows only object summaries (a `DenseVector`, a matrix), not a listing of values like NumPy. This is the same behaviour as the earlier `print(w)` note above, now seen for `eigh` results too.

### Maintainer's position

The printing of these objects (vectors, matrices, results of `eig` calls) needs an overhaul so they print readable values like NumPy. Recorded only; the `eigh` output was not run in this note.

## 2026-12-10: Causal Sets guide ties a causal set to its spacetime

### Observation

The "Causal structure" section of the Causal Sets guide (https://brorh.github.io/pycauset/guides/Causal%20Sets/#causal-structure) says a causal set holds information about the spacetime it was created in. It also says explicitly that coordinates are not stored.

### Maintainer's position (for R2)

- R2 moves away from the causal set depending on a spacetime. Users should be able to create causal sets from posets, which makes the idea that a causal set always carries its spacetime invalid.
- Storing coordinates is to be addressed in R2; that is already in the plan.

Recorded only; the guide and the code were not inspected, so the exact wording that needs to change is not noted here.

## 2026-12-10: printing a bit matrix shows True / False

### Observation

Printing a causal set (bit entries) shows `True` and `False` for its entries. That is technically true, but 1s and 0s are wanted instead.

This applies to basically all bit-matrix printing, not just causal matrices.

Recorded only; not reproduced or checked against the new printing in 9c27bac9.

## 2026-12-10: a causal set is a poset; sprinkling belongs to the spacetime (R2)

### Maintainer's position

- At the most fundamental mathematical level a causal set is a poset, so `pc.causet(...)` should return a partially ordered set. `pc.causet(X)` should work for `X` a causal matrix or a poset.
- This means the module needs a notion of a poset as a fundamental structure. Today everything is centred on the causal matrix, which is essential for computation but not fundamental to the mathematics. How to represent posets numerically is not decided; the maintainer wants to work on it personally and asked not to be given a design for it.
- Sprinkling becomes a method of the spacetime class and returns a causal set. `pc.sprinkle(st, ...)` is also acceptable as an alias. This was already discussed with the cloud agent.
- In R2 the causal matrix stops being the fundamental object. For sprinklings the coordinates are stored instead: storage grows linearly with the number of points, not quadratically, and causal relations can be computed on the fly, which is likely faster than reading them from disk and back. Sprinkling already generates the coordinates, so this is close to where the code effectively is.
- All of this is R2, nothing to act on now.

Context: the discussion started from the question of whether `pc.causet(n=..., spacetime=...)` should sprinkle implicitly. An agent suggestion in that discussion (a separate generator, with spacetime and coordinates as optional metadata) agrees with the position above; the maintainer's wording here is what counts.

## 2026-12-10: natural labelling, and a drawing tool for small causal sets (ideas, R2)

### Natural labelling

The engine is built around naturally labelled causal sets: elements are numbered so that `i < j` in the order implies label(i) < label(j), which makes the causal matrix upper triangular. Being triangular is a large saving in space and time.

Two options:

1. Build the engine around non-natural labellings as well.
2. Convert any other labelling to a natural one before calculating.

The maintainer leans towards the second, especially for calculations and structures where the causal matrix matters. Open question: how to relabel a big causal set efficiently. No answer yet.

### Ways to create a causal set

Causal matrix, poset, sprinkling, and a new idea:

- A function such as `pc.draw()` (name not settled) opens a simple window. Click to add a point; click and drag to draw a line between two points. This is for drawing Hasse diagrams quickly.
- The right-hand side of the window lists other representations of the drawn diagram, such as the poset string and possibly other formats. If the set is small enough, its links and similar could be listed there too.
- A "save" option writes a `.pycauset` file that can be loaded in a script.
- Use case: a specific causal set in mind during a discussion, where you want some of its properties quickly.

Recorded only; no design or code. The string format discussed earlier (the `parse_causal` test function in tests/test.py) is one candidate for the "poset string".

### Export to c-minz's poset editor

PyCauset should be able to export to c-minz's poset editor module and Python library. Before building PyCauset's own editor and renderer, look at what c-minz has already done; it may cover part of the drawing-tool idea above.

Recorded only; I have not looked at his work, so nothing is known yet about its format or API.

## 2026-12-10: poset string format (spec for the work agent, R2)

A text format for writing a causal set by hand, for example `"A<B, B<=C"`. The maintainer wrote the rules; a throwaway reference parser, `parse_causal(text)`, is in tests/test.py. It returns a plain NumPy array and is not part of the module.

### Rules (the maintainer's)

1. **Spaces** are removed before parsing and are invisible.
2. **Commas** separate causal claims.
3. A **claim** is `A x B`:
   - `A` and `B` are identifiers: any string without a comma or a relation symbol, of any realistic length. An identifier names one element throughout the whole causal set.
   - `x` is a relation symbol: `<`, `>`, `=`, `<=` or `>=`. `<=` and `>=` may also be written `≤` and `≥`.
4. A claim can be **nested**: `A x B x C ...`.
5. The string is converted to a **causal matrix**:
   - Identifiers become elements 0, 1, 2, ... in their order of first appearance in the string. That order defines the causal ordering of the format.
   - **Exception:** if every identifier is an integer, the integers themselves are the indices (`1`, `2`, `3` are elements 1, 2, 3). Integer identifiers count from 0.
6. **Equality** `A=B`: the identifier named first in the string, or the lowest number, becomes the identifier of both, everywhere. If `A` appears before `B`, `B` is replaced by `A` everywhere.
7. Checking that the relations are valid is the **user's responsibility**.
8. `X <= X` always holds for every element (so the diagonal is always set).

### What the reference parser does where the rules are silent

These are choices made while writing the test function, not rules. Confirm or change them.

- **Nested claims** are read as adjacent pairs only: `A<B<C` sets `A<B` and `B<C`, not `A<C`. There is no transitive closure and no validation, in line with rule 7.
- **Because of rule 8, `<=` gives the same matrix as `<`** (and `>=` the same as `>`). The symbols differ in writing only.
- **All-integer identifiers:** the matrix has `max + 1` rows, so integers that are never mentioned (and numbers removed by `=`) leave empty rows and columns, with a 0 on the diagonal.
- **Diagonal:** the diagonal is 1 for every element, but PyCauset's current causal matrix has a zero diagonal. When I read python/pycauset/causet.py earlier, its validation said "causal matrix must be reflexive-free (zero diagonal)". Converting a parsed string into a causal set needs a decision on this.
- **Natural labelling:** in the integer case the indices are the user's, so the result need not be upper triangular. Example: `"5<=1"` puts a 1 at row 5, column 1. This ties into the natural-labelling question above.

### Examples (output of the reference parser)

`"A<B, C=A, C<D"`: `C` is replaced by `A`, leaving A, B, D (3 elements). `A<B` and `A<D` are set, plus the diagonal.

```
[[1 1 1]
 [0 1 0]
 [0 0 1]]
```

`"1<=2,2<4,5<=1, 5<6"`: all integers, so they are the indices (7 x 7); rows and columns 0 and 3 are empty.

```
[[0 0 0 0 0 0 0]
 [0 1 1 0 0 0 0]
 [0 0 1 0 1 0 0]
 [0 0 0 0 0 0 0]
 [0 0 0 0 1 0 0]
 [0 1 0 0 0 1 1]
 [0 0 0 0 0 0 1]]
```

## 2026-12-10: `pc.causet(C)` cannot make a causal set from a causal matrix

### Observation

A causal matrix was built with the `parse_causal` test function (tests/test.py), then `pc.causet(C)` was called. It failed, because `pc.causet` strictly expects an `n` first. There is no way to initialise a causal set directly from a given causal matrix this way.

### Maintainer's position

`pc.causet(X)` should accept a causal matrix (and, later, a poset). This is the same wish as the poset note above, now hit in practice.

### Pointers (from earlier reading, not tested)

- The Causal Sets API page documents a `matrix` keyword (`CausalSet(n, matrix=M)`), so a matrix may only be accepted as a keyword together with `n`, not as the first argument. Not checked.
- The same page says a matrix of another dtype raises `TypeError`, and the validation in python/pycauset/causet.py requires a zero diagonal. The `parse_causal` output is an `int` array with a diagonal of 1s, so it would be refused for those reasons too, even once the call shape is fixed. The failing call's exact error message was not recorded.

## 2026-12-10: plotly is not installed with pycauset

### Observation

`plotly` is not installed automatically with PyCauset. It had to be installed by hand (`pip install plotly`) before `pc.plot_hasse` could be used.

### Maintainer's position

Plotly ought to be installed automatically with PyCauset.

### Pointer (from reading pyproject.toml, not tested)

pyproject.toml lists `plotly>=5.0.0` only as an optional dependency (the `plot` extra, with the comment "pycauset.vis (plotly figures); the engine does not need it") and in the `test` extra. The required dependencies are just `numpy>=2.0`. So `pip install pycauset` does not bring it in; `pip install pycauset[plot]` would.

## 2026-12-10: a simple `pc.plot` (R1), and embedding overlays (maybe R3)

### Maintainer's position

- **For R1:** an easier plotting entry point. `fig = pc.plot(c)` should just plot a Hasse diagram. `pc.plot_hasse(c)` must keep working too.
- **Idea, not decided:** `pc.plot_embedding(fig)` would alter `fig` so that its visual representation also shows an embedding, for example the causal diamond. It is not clear this is always possible: it depends on the causal set having an embedding, and not every causal set does. To be discussed further.
- c-minz on GitHub has a repository with a lot of plotting work. Look at it before deciding. The embedding part may be more of an R3 item.

Recorded only; nothing was checked or implemented. I did not look at c-minz's repository, and I did not check whether `pc.plot` already exists in the module.

## 2026-12-10: upload a `.pycauset` file to the PyCauset GitHub site and explore it in a GUI (R2/R3 idea)

### Maintainer's position

On PyCauset's GitHub pages site, a user should be able to upload a `.pycauset` file and get a GUI to interact with it quickly, for example buttons to switch between a Hasse diagram, a heatmap and other plots.

This is an idea for R2 or R3. It sits close to the drawing-tool idea above (a small window for building a causal set and listing its properties), and to the plotting note (`pc.plot`).

Recorded only; no design, nothing checked. Open for whoever designs it: how a static GitHub Pages site would read the file format (the browser would need its own reader), and whether the data stays in the browser.

## 2026-12-10: Causal Sets guide, "Analyzing the causal structure" examples

Page: https://brorh.github.io/pycauset/guides/Causal%20Sets/#analyzing-the-causal-structure

### Observation

- The examples use `x, y = 0` as the two test elements. That is a weak choice for illustrating intervals and links between `x` and `y`, because here `x = y`.
- The section shows no results next to the code, and no picture. For a specific seed it should show the computed result together with a visual representation (for example a Hasse diagram), so the reader can see what is being calculated.

Recorded only; the guide was not opened, so this is as reported by the maintainer.

## 2026-12-10: open discussions (R2): coordinates from a causal matrix, and how a poset is represented

### Coordinates from a causal matrix or poset

A discussion is needed on how to create coordinates from a causal matrix or poset (an embedding). Not decided; nothing to act on yet. This connects to the R2 plan to store coordinates for sprinklings, and to the `pc.plot_embedding` idea above (not every causal set has an embedding).

### How to represent a poset

The maintainer's lean (not a decision): the causal matrix is the fundamental object.

- Pragmatic argument: massive causal sets will almost always come from sprinkling, and a sprinkling's coordinates give its relations immediately, so storing them is effectively storing the causal matrix. Small and medium causal sets are the opposite case, where the size of the matrix is not an issue.
- Following the lazy approach, links are saved when the causal set was generated in a way that produces them. For small and medium posets, computing the links when they are not stored is not expected to be a problem.

Agent's view and possible exceptions to "massive means sprinkled" (from background knowledge, not checked against the code or the literature):

- Transitive percolation and sequential growth models, and Monte Carlo over random posets: massive, but not given by coordinates. (2-orders are the exception that fits: two permutations give the relation.)
- Real data posets, such as citation networks or dependency graphs: huge, given as links, and the closure can be much larger than the links.
- Sprinklings into curved spacetimes with no cheap closed-form causality test: relations must be computed and stored.
- Edited or user-supplied relations (for example from a poset editor) that no longer match the original coordinates.
- Project rule (CLAUDE.md): no result caching outside the derived-value cache, so stored links need to be either explicit data or go through that cache. The maintainer agrees with this for R1 but wants to revisit it for R2.
