# Documentation scores, night of 2026-12-11

Rounds of the plan in `review/HANDOFF_DOCS.md` (section 5). Every judge is a fresh
subagent (Sonnet) given only the persona, the pages and the grading instructions. Newest round
on top. Scores: 7 = fine, 9 = a pleasure. "Before" is the first judge, "after" the re-judge
of the rewritten page (a different persona where noted).

**Subagents used: 3 of 30.**

## Resume note (for a restarted session)

- Branch `claude/project-thread-dtlb6m`, committed after each round; nothing pushed (the user
  asked to be asked before pushing).
- Linux build: pybind11 2.x from pip (`pip install "pybind11<3"`, `-Dpybind11_DIR=$(python -m
  pybind11 --cmakedir)`), Eigen from `apt install libeigen3-dev`, Spectra cloned with git
  (`git clone -b v1.0.1 https://github.com/yixuan/spectra /tmp/spectra`,
  `-DFETCHCONTENT_SOURCE_DIR_SPECTRA=/tmp/spectra`): the proxy refuses GitHub archive downloads.
- Next pages to judge: see "Queue" below.

## Queue

Judged and rewritten, waiting for a fresh re-judge: Causal Sets, Analyzing a Causal Set (round
1, re-judge in round 2 with the physics persona).
Not judged yet: README, home page, Installation, Quickstart, Pauli-Jordan, Visualization,
Examples, Saving and Loading Data, The PyCauset File Format, NumPy Integration, Storage and
Memory, Vector Guide, Linear Algebra Operations, NxM Support, Lazy Evaluation, Value Bounds,
Performance Guide, Advanced Usage, the 15 how-tos, the API index and class pages.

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

- (none yet)
