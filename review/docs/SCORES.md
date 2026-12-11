# Documentation scores, night of 2026-12-11

Rounds of the plan in `review/HANDOFF_DOCS.md` (section 5). Every judge is a fresh
subagent (Sonnet) given only the persona, the pages and the grading instructions. Newest round
on top. Scores: 7 = fine, 9 = a pleasure. "Before" is the first judge, "after" the re-judge
of the rewritten page (a different persona where noted).

**Subagents used: 6 of 30.**

## Resume note (for a restarted session)

- Branch `claude/project-thread-dtlb6m`, committed after each round; nothing pushed (the user
  asked to be asked before pushing).
- Linux build: pybind11 2.x from pip (`pip install "pybind11<3"`, `-Dpybind11_DIR=$(python -m
  pybind11 --cmakedir)`), Eigen from `apt install libeigen3-dev`, Spectra cloned with git
  (`git clone -b v1.0.1 https://github.com/yixuan/spectra /tmp/spectra`,
  `-DFETCHCONTENT_SOURCE_DIR_SPECTRA=/tmp/spectra`): the proxy refuses GitHub archive downloads.
- Next pages to judge: see "Queue" below.

## Queue

Rewritten after round 2, waiting for a re-judge: Pauli-Jordan, Causal Sets, Analyzing (round 3,
default persona), README and home page (index "How it is built" still 5).
Not judged yet: Installation, Quickstart,
Examples, Saving and Loading Data, The PyCauset File Format, NumPy Integration, Storage and
Memory, Vector Guide, Linear Algebra Operations, NxM Support, Lazy Evaluation, Value Bounds,
Performance Guide, Advanced Usage, the 15 how-tos, the API index and class pages.

## Round 2

Judges: D (physics PhD student: Causal Sets and Analyzing as re-judges of round 1, Pauli-Jordan
new), E (default persona: README, home page, Visualization). Re-judge F (30-second reader:
README, home page, Visualization). Visualization lost "Your own spacetime" (extension-author
detail) and gained the figure its "Figures for a paper" section described.

| page | section | before | after | main complaint (before; after) |
|---|---|---|---|---|
| Causal Sets | opening | 7 (r1) | 9 | |
| Causal Sets | Sprinkling | 5 (r1) | 7 | coordinates wall (cut to volume 1/2 after) |
| Causal Sets | Fixed n or density | (r1 7) | 8 | |
| Causal Sets | Seeds | 6 (r1) | 8 | |
| Causal Sets | Coordinates | 5 (r1) | 7 | no use given (added after) |
| Causal Sets | The causal matrix | 6 (r1) | 7 | int8 overflow question (dtype rule stated after) |
| Causal Sets | From an order | 5 (r1) | 8 | |
| Causal Sets | Synthetic orders | 7 (r1) | 7 | no transitive percolation example (added after) |
| Causal Sets | As a NumPy array | 5 (r1) | 7 | |
| Causal Sets | Saving and loading | 6 (r1) | 8 | |
| Causal Sets | Large causal sets | 5 (r1) | 6 | threshold demo is a test trick (cut to a result and a link after) |
| Analyzing | Relations | 7 (r1) | 7 | three identities in one paragraph (made a list after) |
| Analyzing | Chains, layers | 7 (r1) | 7 | 2 sqrt n unexplained (normalisation and reference added after) |
| Analyzing | Counting chains | 6 (r1) | 6 | no payoff (merged into abundances after) |
| Analyzing | Interval abundances | 6 (r1) | 6 | action not named (Benincasa-Dowker named, figure first after) |
| Analyzing | Estimating the dimension | 8 | 8 | |
| Analyzing | Checking an order | 6 (r1) | 7 | |
| Pauli-Jordan | opening | 6 | (r3) | dense, no preview |
| Pauli-Jordan | Build it | 7 | (r3) | internals; "antisymmetric complex" confusing |
| Pauli-Jordan | The whole spectrum | 8 | (r3) | n/(2 pi k) looked wrong against k = 1 (checked: it holds for k >= 2; said so) |
| Pauli-Jordan | In four dimensions | 6 | (r3) | uses k before it is explained (moved after) |
| Pauli-Jordan | Largest eigenpairs | 6 | (r3) | solver internals |
| Pauli-Jordan | Sizes and costs | 6 | (r3) | Krylov jargon (merged into "Memory and precision") |
| Pauli-Jordan | Precision | 7 | (r3) | |
| Pauli-Jordan | Other solvers | 5 | (r3) | catalogue; D only valid in 2D (said so) |
| README | lead | 6 | 7 | no why; storage internals |
| README | Installation | 7 | 8 | macOS not said up front (fixed) |
| README | License | 6 | 6 | contact line and AI note at the end (left: the maintainer's own words) |
| home | What PyCauset is | 4 | 6 | duplicated README, no why |
| home | A first look | 8 / 6 | 8 | random 500 x 500 solve (now a 2 x 2 literal) |
| home | How it is built | 5 | 5 | internals with no number (rewritten again after) |
| home | Where to go next | 6 | 7 | |
| Visualization | opening | 7 | 9 | |
| Visualization | The embedding | 6 | 8 | |
| Visualization | The Hasse diagram | 7 | 7 | "Hasse diagram" undefined; product order unexplained |
| Visualization | The causal matrix | 6 | 7 | |
| Visualization | In the terminal | 5 | 6 | `previous` reused instead of restored (fixed after) |
| Visualization | Large sets | 5 | 8 | |
| Visualization | Figures for a paper | 8 | 8 | |
| Visualization | Your own spacetime | 4 | (cut) | |

## Round 1

Judges: A (default persona: User Guide, Causal Sets, Analyzing), B (default persona: Matrix
Guide, Structured Operation Tables, Differences). Re-judge C (NumPy power user: User Guide,
Matrix Guide, Differences). Structured Operation Tables (5/5/8) folded back into the Matrix
Guide as one table plus a paragraph, and removed.

| page | section | before | after | main complaint (before; after) |
|---|---|---|---|---|
| User Guide | opening | 6 | 7 | no reason to care; still lists surprises without a pitch |
| User Guide | Matrices, vectors and causal sets | 6 | 6 | physics with no motivation; for the power user, the causal set is a detour |
| User Guide | Structure is the class | 6 | 8 | design rule instead of result; fixed |
| User Guide | Dtypes | 7 | 8 | departures from NumPy shown as virtues; fixed |
| User Guide | Views / behave as copies | 6 | 7 | "never shares data" vs "no cost" unexplained (fixed after: copy on first write) |
| User Guide | Lazy results | 6 | 6 | internals; the timing caveat should come first (moved first after the re-judge) |
| User Guide | Saving / larger than memory | 7 | 7 | no numbers for the memory limit |
| User Guide | NumPy in and out | 8 | 8 | |
| User Guide | See also / Where next | 7 | 8 | |
| Causal Sets | opening | 7 | (r2) | "sprinkle" before it is explained; property table in the intro |
| Causal Sets | Sprinkling into Minkowski space | 5 | (r2) | notation wall |
| Causal Sets | Seeds | 6 | (r2) | wordy; weak proof |
| Causal Sets | Coordinates | 5 | (r2) | internals |
| Causal Sets | The causal matrix | 6 | (r2) | print fussing, conventions; the C.dot(C) point buried |
| Causal Sets | From an order | 5 | (r2) | jargon (transitive, naturally labelled), option table |
| Causal Sets | Synthetic orders | 7 | (r2) | "null models" unexplained |
| Causal Sets | What a causal set holds | 5 | (r2) | ownership internals |
| Causal Sets | Saving and loading | 6 | (r2) | lazy loading, verify table |
| Causal Sets | Large causal sets | 5 | (r2) | test-harness setup block |
| Analyzing | opening | 8 | (r2) | |
| Analyzing | Past, future, intervals | 8 | (r2) | |
| Analyzing | Relations | 7 | (r2) | binomial, axis fussing |
| Analyzing | Links | 8 | (r2) | |
| Analyzing | Chains, antichains, layers | 7 | (r2) | developer note; layer definition hard to parse; 2 sqrt n aside |
| Analyzing | Counting chains | 6 | (r2) | no use given |
| Analyzing | Interval abundances | 6 | (r2) | no reason to want N_k |
| Analyzing | Estimating the dimension | 8 | (r2) | |
| Analyzing | Checking an order | 6 | (r2) | jargon, niche |
| Matrix Guide | opening | 8 | 8 | |
| Matrix Guide | Making a matrix | 8 / 6 | 7 | causal-set jargon in the constructors |
| Matrix Guide | The structure classes | 6 | 7 | physics names in the "typical use" column |
| Matrix Guide | Choosing a class | 7 | (merged) | |
| Matrix Guide | What an operation returns | 7 | 6 | a wall of rules (rewritten as one table after the re-judge) |
| Matrix Guide | dtypes | 7 | 6 | repeats the other pages (cut to a link after the re-judge) |
| Matrix Guide | Views / Transposes and slices | 6 | 7 | "no copy" vs "no shared writes" (explained after) |
| Matrix Guide | Indexing and assignment | 7 | 7 | dense bullets |
| Matrix Guide | Comparisons | 8 | 8 | |
| Matrix Guide | Block matrices | 6 | 5 | no reason to use one (a reason added after) |
| Matrix Guide | Storage / Where a matrix lives | 6 | 7 | |
| Matrix Guide | See also | 8 | 7 | |
| Differences | opening | 9 | 9 | |
| Differences | Integers do not wrap | 9 | 8 | |
| Differences | Small dtypes stay small | 6 | 7 | 8-line warnings setup (removed) |
| Differences | Results do not share writes | 7 | 7 | repeated on three pages |
| Differences | Operators do not take lists | 8 | 8 | |
| Differences | No floating-point warnings | 7 | 7 | |
| Differences | Linear algebra | 6 | 7 | |
| Differences | Matrices and vectors / Vectors | 6 | 7 | unrelated bullets (split up) |
| Differences | Structure is stored | 7 | 8 | |
| Differences | What PyCauset does not have | 8 | 8 | should come first (moved first) |
| Differences | Edge cases | 6 | 7 | |

## For the maintainer

- `pc.set_bool_print` returns the previous setting as a dict that it does not take back
  positionally (`pc.set_bool_print(previous)` raises `ValueError`); `**previous` works, and the
  Visualization guide now says so. Accepting the dict would be friendlier.
- README ends with the contact line and "This repository contains AI-generated code."; two
  judges found that an odd last note. Left as written, since it is your statement.
