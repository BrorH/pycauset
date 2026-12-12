# Documentation scores, night of 2026-12-11

Rounds of the plan in `review/HANDOFF_DOCS.md` (section 5). Every judge is a fresh
subagent (Sonnet) given only the persona, the pages and the grading instructions. Newest round
on top. Scores: 7 = fine, 9 = a pleasure. "Before" is the first judge, "after" the re-judge
of the rewritten page (a different persona where noted).

**Subagents used: 29 of 30.** Bror asked for more rounds after round 9 ("some things may have been made a little too simple: the home page doesn't even mention that it does ridiculously large matrices").

## Summary (stopping after round 9)

**What improved.** Every guide, the README, the home page, the API index, the CausalSet and
DenseMatrix class pages and seven how-tos were judged at least once and rewritten from the
judges' quotes. The pattern of the rewrites: a sentence saying why first, terms defined where
they appear, NumPy differences stated plainly, examples as doctested sessions with real output,
developer detail cut or collapsed. Typical moves of re-judged sections: User Guide, Matrix
Guide, Value Bounds and NumPy Integration openings from 5-6 to 7-9; Linear Algebra opening 6 to
8; home "How it is built" 5 to 8; CausalSet page opening 5 to 7; Pauli-Jordan how-to "How far it
goes" 5 to 8; Save and Reload "A matrix" 6 to 8; Eigenvalues "Only the largest few" 5 to 7.
Wrong statements found and fixed along the way: `pc.lu` factors called triangular (they are
dense), an off-by-5% eigenvalue law, a wrong interval, the Pauli-Jordan matrix called
antisymmetric (it is Hermitian), the API index saying only the symmetric eigensolvers take `k`,
an Advanced Usage table listing a memory-pool section that does not exist.

**What scores lowest.** The File Format page (5-6 in most sections: it is half contributor
material by nature), the API index's settings and diagnostics sections (5-6), the CausalSet
class page's parameter and method entries (5: edge cases dominate), Advanced Usage's IO traces
and debug log (5-6), and the physics pages when read by a non-physicist (Pauli-Jordan 3-4 for
the NumPy persona, 6-8 for the physics persona). Judges disagree by up to 2 points on unchanged
sections, so single-point moves are noise.

**What next.** Judge the four how-tos never judged (Intervals Chains and Layers, Invert or
Factor, Norms Rank and Reductions, Progress and Ctrl-C), the remaining class pages and the
function pages (via docstrings and `tools/gen_api_docs.py`). Re-judge Analyzing, Visualization,
Vector Guide and Differences from NumPy for drift. Consider whether the File Format page's
"Four parts" and "Files you will see" belong in the internals page instead.

## Resume note (for a restarted session)

- Branch `claude/project-thread-dtlb6m`, committed after each round; nothing pushed (the user
  asked to be asked before pushing).
- Linux build: pybind11 2.x from pip (`pip install "pybind11<3"`, `-Dpybind11_DIR=$(python -m
  pybind11 --cmakedir)`), Eigen from `apt install libeigen3-dev`, Spectra cloned with git
  (`git clone -b v1.0.1 https://github.com/yixuan/spectra /tmp/spectra`,
  `-DFETCHCONTENT_SOURCE_DIR_SPECTRA=/tmp/spectra`): the proxy refuses GitHub archive downloads.
- Next pages to judge: see "Queue" below.

## Queue

Waiting for a re-judge: Pauli-Jordan (physics persona), Causal Sets, Analyzing, Linear Algebra
(opening, what a product returns), Lazy Evaluation and Saving and Loading (rewritten again in
round 5), Quickstart (two sentences added), Examples (physics persona; the NumPy persona scored
it as off-topic), Advanced Usage (bool print, IO traces, debug log).
Not judged yet: Installation, The PyCauset File Format, NxM Support (judged r3, 7-8, not
rewritten), the 15 how-tos, the API index and class pages.

## Round 12 (2026-12-12, prose)

Bror: "it reads a bit awkwardly some places". The grading prompt gained one clause asking
judges to quote sentences that read awkwardly and to list the 15 worst. Judges AD (default:
README, home, Quickstart, User Guide, Causal Sets) and AE (NumPy user: Matrix Guide, Linear
Algebra, Lazy Evaluation, Storage and Memory) quoted 30 sentences; all were rewritten. Re-judge
AF (technical editor: README, Quickstart, User Guide, Matrix Guide, Lazy Evaluation) quoted 15
more, mostly rewritten too. AF also found a contradiction introduced in round 12 (a causal
product called "computed when formed", while `C.dot(C)` is lazy and only longer chains are
computed: checked in code and fixed) and a wrong ratio (dense float64 against one bit per pair
is 128 times, not 64).

| page | section | AD / AE | AF |
|---|---|---|---|
| README | lead / license | 6 / 5 | 7 / 6 |
| Quickstart | opening / matrices / causal set / lazy / spectrum | 6 / 8 / 6 / 6 / 5 | 8 / 9 / 7 / 6 / 6 |
| User Guide | opening / matrices / transposes / lazy | 6 / 7 / 7 / 7 | 6 / 7 / 7 / 7 |
| Matrix Guide | making / what an operation returns / dtypes / indexing | 7 / 6 / 6 / 7 | 7 / 6 / 7 / 6 |
| Lazy Evaluation | opening / why it pays / what waits / timing | 7 / 6 / 6 / 6 | 7 / 6 / 5 (contradiction, fixed) / 6 |

## Round 11

Judge AB (API persona) on how-tos not judged before; rewrites; re-judge AC (default).
Rewritten: Threads and Memory (memory settings say when to change them, the pool demoted to a
table row, the trace section says why; the threads paragraph no longer reads as contradicting
"every core"), Build a Structured Matrix (the "why" with numbers moved to the opening, then
trimmed after AC), Time an Operation ("three more things" rewritten; a claim that reading one
entry of a dense product leaves it unformed was tested, found false, and removed).

| page | section | AB | AC | main complaint |
|---|---|---|---|---|
| Build a Structured Matrix | opening / constructors / triangular / what operations keep / why | 7 / 8 / 6 / 6 / 6 | 6 / 8 / 6 / 6 / (moved up) | opening too long (trimmed after AC) |
| Choose a dtype | opening / naming / choices / never wrap / single / linear algebra | 8 / 7 / 8 / 8 / 7 / 8 | | |
| Solve a Linear System | opening / square / triangular / least squares / why | 9 / 9 / 7 / 8 / 7 | | |
| Time an Operation | opening / where time goes / fairly / three more things | 8 / 7 / 9 / 5 | 8 / 8 / 9 / 6 | |
| Threads and Memory | opening / threads / memory / files / trace | 8 / 7 / 5 / 8 / 4 | 8 / 7 / 6 / 7 / 6 | |

## Round 10

Bror's note: the front pages had lost the point that PyCauset handles very large matrices.
Rewritten before judging: the home tagline and "What PyCauset is" (three bullets: larger than
memory, with the million-event run; only what the structure needs; only what you ask for),
README lead and bullets, a "Larger than memory" section in the Quickstart, the User Guide
opening. Judge Z (NumPy power user), then rewrites (home "How it is built" as results, slice
assignment answered in the User Guide, larger-than-memory paragraph with the default and what
needs RAM, Quickstart's save without visible temp-folder setup), re-judge AA (default). AA's
main complaint was the million-event numbers repeated on four pages; they now stay on the home
page and README only, rounded to minutes.

| page | section | Z (NumPy user) | AA (default) | main complaint |
|---|---|---|---|---|
| README | lead / installation / license | 5 / 7 / 6 | 6 / 8 / 7 | physics before the NumPy hook |
| home | hero / what it is / first look / how built / where next | 8 / 6 / 8 / 5 / 6 | 8 / 5 / 8 / 6 / 6 | numbers wall (cut after AA) |
| Quickstart | matrices / causal set / products / structure / lazy | 9 / 5 / 8 / 8 / 7 | 8 / 7 / 8 / 7 / 6 | |
| Quickstart | saving / spectrum / larger than memory | 5 / 5 / 7 | 7 / 5 / 6 | spectrum is physics |
| User Guide | opening / matrices / structure / dtypes | 7 / 7 / 7 / 7 | 6 / 7 / 6 / 7 | |
| User Guide | transposes / lazy / saving-larger / NumPy | 6 / 8 / 6 / 8 | 6 / 7 / 5 / 8 | rewritten after AA |

## Round 9

Judge X (30-second reader: README, home, Installation, File Format). Rewritten: home "What
PyCauset is" (shorter, says why), File Format (opening as three bullets, the "what travels
where" table collapsed behind a summary line, computed results and checksum sections lead with
what you do). Re-judge Y (default: home, File Format, Eigenvalues how-to).

| page | section | before (X) | after (Y) | main complaint |
|---|---|---|---|---|
| README | lead / installation / docs / status / license | 7 / 8 / 8 / 8 / 6 | | the AI-code note is Bror's (left) |
| home | hero / what it is / first look / how built / where next | 8 / 6 / 8 / 7 / 7 | 8 / 7 / 8 / 8 / 6 | "Look inside" cards are for developers |
| Installation | opening / requirements / dependencies / source / rebuilding | 9 / 8 / 7 / 8 / 7 | | |
| File Format | opening / parts / travels / results / checksum | 6 / 5 / 4 / 5 / 6 | 6 / 5 / 5 / 6 / 6 | contributor material |
| File Format | lazily / files / versions | 7 / 5 / 8 | 6 / 5 / 7 | |
| Eigenvalues how-to | top few / skew / which | 5 (V) / 5 / 7 | 7 / 6 / 8 | |

## Round 8

Rewritten from round 7's judge S: Eigenvalues how-to (top-k with a timing, the Pauli-Jordan
matrix no longer called antisymmetric, which was wrong: it is Hermitian; antisymmetric matrices
via `1j * A` and `eigvalsh`; the "Why" section folded into "Only the largest few"), Save and
Reload (saved results shown coming back; lazy save explained), Sprinkle how-to, Bigger than RAM
(the 4 MB worked out), DenseMatrix page (`random` explained, example as a session). Re-judge V
(default persona). Judge W (API persona) on pages not judged before: Installation, The PyCauset
File Format, DenseMatrix.

Following the rule, the Sprinkle how-to's opening (6 -> 4) and Count (6 -> 5) were reverted to
round 7's text; the Eigenvalues "top few" change (6 -> 5) was kept because it fixed a wrong
statement. After W: Installation's contributor rebuild section cut to a link to Build System;
the File Format page opens with why (66 KB against 8 MB, opens in milliseconds), the "what
travels where" section starts with a one-line summary and lost its off-topic class example, and
the versions section says to keep `.npy` copies of data you want to keep.

| page | section | before | after | main complaint |
|---|---|---|---|---|
| Eigenvalues how-to | opening / all / top few / which / skew | 8 / 8 / 6 / 9 / 5 | 7 / 7 / 5 / 7 / 5 | two antisymmetric routes, no pick |
| Save and Reload how-to | causal set / matrix / immediate / what a save does | 7 / 6 / 8 / 6 | 6 / 8 / 7 / 6 | "sprinkled" cold |
| Sprinkle how-to | opening / sprinkle / count / chains | 6 / 7 / 6 / 6 | 4 / 5 / 5 / 6 | opening and count reverted |
| Bigger than RAM how-to | opening / nothing to switch on / at scale / what works | 8 / 6 / 7 / 8 | 8 / 6 / 7 / 6 | demo changes a global setting |
| Installation | opening / requirements / dependencies / source / rebuilding | 9 / 8 / 6 / 6 / 3 (W) | | rebuilding cut to a link after W |
| File Format | opening / parts / travels / results / checksum / lazily / files / versions | 7 / 5 / 4 / 6 / 7 / 7 / 6 / 5 (W) | | rewritten after W |
| DenseMatrix page | opening / parameters / methods / example | 8 / 7 / 5 / 7 (T) | 8 / 8 / 6 / 8 (W) | |

## Round 7

Judges: S (API persona: six how-tos), T (API persona: API index, CausalSet class page,
DenseMatrix class page). Re-judge U (default: API index, CausalSet page, Pauli-Jordan how-to).
Rewritten: the CausalSet page (plain opening with a doctested example first; the 200-word
`matrix` bullet split into a "A given matrix" list; "relabelling comes in a later release"
removed; plain first lines for `layers` and `myrheim_meyer_dimension`), the API index (example
as a `pycon` session without `type(...).__name__`; structure classes say why; the eigenvalue
paragraph now says all four functions take `k`, which it had said only of the symmetric ones;
lazy evaluation says what it means for you), the Pauli-Jordan how-to (a reason in the task
line, simpler matrix demo, no residual check, the 4D point first, benchmark numbers from
BENCHMARKS.md instead of the hardware story).

| page | section | before (S or T) | after (U) | main complaint |
|---|---|---|---|---|
| API index | opening / creating / structure classes | 6 / 6 / 5 | 6 / 6 / 5 | a map, not a start page (by design) |
| API index | eigenvalues / lazy / storage / diagnostics | 5 / 5 / 6 / 6 | 6 / 5 / 5 / 5 | developer settings listed |
| API index | causal sets / spacetimes / synthetic / vis | 5 / 6 / 6 / 6 | 5 / 7 / 7 / 7 | causal set never defined here |
| API index | element-wise / bitwise / products / solving / decompositions | 8 / 7 / 7 / 8 / 8 | 7 / 6 / 7 / 7 / 8 | |
| CausalSet page | opening / parameters / properties / methods | 5 / 3 / 4 / 5 | 7 / 5 / 5 / 5 | edge cases dominate the reference |
| CausalSet page | printing / NumPy / example / see also | 7 / 6 / 7 / 8 | 6 / 6 / (moved to the top) / 7 | |
| DenseMatrix page | opening / parameters / methods / example | 8 / 7 / 5 / 7 | not rewritten | `random` returns bool without a reason |
| Pauli-Jordan how-to | opening / matrix / top / eigenvectors | 5 / 6 / 8 / 5 | 4 / 6 / 8 / 5 | physics for a reader without it |
| Pauli-Jordan how-to | 4D / checking / how far | 5 / 6 / 5 | 5 / 6 / 8 | |
| Sprinkle how-to | opening / sprinkle / matrix / count / chains | 6 / 7 / 8 / 6 / 6 | not rewritten | Myrheim-Meyer formula unasked |
| Eigenvalues how-to | opening / all / top few / which / skew / why | 8 / 8 / 6 / 9 / 5 / 6 | not rewritten | skew section three overlapping functions |
| Bigger than RAM how-to | opening / nothing to switch on / at scale / what works | 8 / 6 / 7 / 8 | not rewritten | contrived 1 MiB threshold demo |
| Save and Reload how-to | opening / causal set / matrix / immediate / options / what a save does | 8 / 7 / 6 / 8 / 8 / 6 | not rewritten | kept results claimed, not shown |
| Convert to NumPy how-to | opening / in / out / mixing / files / why | 9 / 8 / 8 / 8 / 7 / 7 | not rewritten | |

## Round 6

Judges: P (physics PhD student: Pauli-Jordan, Examples, Analyzing), Q (default: Causal Sets,
Linear Algebra, Advanced Usage). Re-judge R (NumPy power user: Causal Sets, Linear Algebra,
Pauli-Jordan). The NumPy persona is the wrong reader for the two physics pages (it scored the
Pauli-Jordan opening 3 where the physics reader gave 8), so its physics scores are recorded but
not acted on. Fixed from P's quotes: $W - W^T$ now says why it equals $i\Delta$ ($W$ is
Hermitian); the top-k pairs are said to come positive then negative (checked: `eigh(k=6)` gives
+,-,+,-,...); $n^2/16$ bytes explained as one bit per pair above the diagonal; the antisymmetric
section (4) folded into See also; Examples 3 says the $n/(2\pi k)$ law holds from k = 2; Examples
4 got a reason. Fixed from Q's quotes: Advanced Usage's table no longer lists a memory pool that
has no section; bool print and IO traces explained; Linear Algebra opening split into two
bullets, top-k section with a measured timing (0.03 s for k = 10 against 0.7 s for the whole
spectrum, n = 2000, 4 cores) and the example before the figure; skew-symmetric `k` explained.

| page | section | before (P or Q) | after (R, NumPy persona) | main complaint |
|---|---|---|---|---|
| Pauli-Jordan | opening / build / whole spectrum | 8 / 6 / 8 | 3 / 3 / 4 | persona mismatch |
| Pauli-Jordan | largest eigenpairs / 4D / memory | 7 / 6 / 6 | 6 / 5 / 7 | 4D call has no example |
| Pauli-Jordan | antisymmetric matrix | 4 | removed | |
| Examples | opening / 1 / 2 / 3 / 4 / 5 | 7 / 7 / 6 / 7 / 5 / 6 | not re-judged | |
| Analyzing | opening / past-future / relations / links | 8 / 9 / 8 / 8 | | |
| Analyzing | chains / abundances / dimension / checking | 7 / 7 / 7 / 6 | | checking is for developers |
| Causal Sets | opening / sprinkling / density / seeds | 7 / 6 / 7 / 8 | 6 / 4 / 5 / 7 | physics first; sprinkling rewritten again after R |
| Causal Sets | coordinates / causal matrix / from an order | 7 / 8 / 7 | 6 / 7 / 6 | |
| Causal Sets | synthetic / NumPy / saving / large | 7 / 8 / 8 / 7 | 5 / 8 / 7 / 8 | "poset" undefined |
| Linear Algebra | opening / products / what a product returns | 6 / 8 / 6 | 8 / 8 / 6 | causal example in a plain section |
| Linear Algebra | exact integers / lazy / element-wise | 9 / 6 / 7 | 9 / 6 / 7 | no abs, sqrt, exp, ** buried |
| Linear Algebra | top k / repeated / skew | 6 / 7 / 6 | 6 / 7 / 6 | top k reordered after R |
| Linear Algebra | size / errors / NumPy map | 6 / 8 / 8 | 8 / 8 / 9 | NumPy map belongs near the top |
| Advanced Usage | opening / threshold / reserve / threads | 8 / 7 / 6 / 7 | | hidden setup blocks |
| Advanced Usage | bool print / IO traces / debug log / warnings | 8 / 5 / 6 / 8 | | |

## Round 5

Judges: M (default: Performance Guide, Advanced Usage, Examples), N (default: home page as a
re-judge, Lazy Evaluation, Saving and Loading Data). Re-judge O (NumPy power user: Performance
Guide, Advanced Usage, Examples). Judge M's per-section scores were lost to a context reset
before they were written here; its main complaints were that Examples 1 and 3 had no "why
would I want this", and Advanced Usage's demos were set up in ways a reader could not follow.

Judge N (re-judge of rounds 3-4 rewrites):

| page | section | score | main complaint |
|---|---|---|---|
| home | How it is built | 7 (was 5) | |
| Lazy Evaluation | opening / first look / why / where time / views | 6 / 7 / 7 / 7 / 6 | |
| Lazy Evaluation | causal views / products / not lazy | 5 / 5 / 5 | rewritten after (one table, causal matrices example) |
| Lazy Evaluation | forcing / timing / remembered / guarantees | 7 / 7 / 7 / 6 | guarantees cut to a paragraph |
| Saving and Loading | opening / save-load / what a file keeps | 8 / 9 / 7 | |
| Saving and Loading | lazy / causal sets / computed results / opening large | 7 / 7 / 6 / 7 | |
| Saving and Loading | changing / NumPy files / block matrices | 6 / 5 / 4 | rewritten after (unnested NumPy files, small block example) |

Re-judge O (NumPy power user, after the rewrites):

| page | section | score | main complaint |
|---|---|---|---|
| Performance Guide | opening / structure / dtype / vs NumPy | 8 / 7 / 7 / 8 | no structured timings in text, only in the figure |
| Performance Guide | laziness | 6 | no example up front, mixed n^3 / $n^3$, materialize unexplained (fixed after) |
| Performance Guide | threads / memory and disk / avoid / see also | 6 / 6 / 7 / 7 | import order without a symptom; 1 GiB file switch without a why |
| Advanced Usage | opening / memory threshold / reserve | 7 / 6 / 6 | settings table up front; demo folders hidden |
| Advanced Usage | threads / several Python threads / progress / exports | 7 / 7 / 8 / 7 | |
| Advanced Usage | bool print / IO traces / debug log | 5 / 5 / 6 | developer detail (kernel names, storage states) |
| Advanced Usage | warnings / see also | 8 / 7 | |
| Examples | opening / 1 / 2 / 3 | 7 / 5 / 5 / 6 | physics terms for a NumPy reader (persona mismatch) |
| Examples | 4 Laplacian / 5 save / see also | 8 / 7 / 7 | |

## Round 4

Judges: J (default: Lazy Evaluation, Storage and Memory, Saving and Loading Data), K (default:
Quickstart as a drift check, NumPy Integration, Value Bounds). Re-judge L (30-second reader:
NumPy Integration, Storage and Memory, Value Bounds). The Quickstart, a hand-written reference
page, got only one sentence defining a causal set and one saying what the spectrum is for
(judge K: opening 6, a causal set 5, spectrum 4; the rest 6-8).

| page | section | before | after | main complaint (before; after) |
|---|---|---|---|---|
| Value Bounds | opening | 8 | 9 | |
| Value Bounds | How the type is chosen | 5 | 7 / 8 | seven rules in one wall (split, internals cut) |
| Value Bounds | Counting with a causal matrix | 5 | 6 | causal matrix undefined |
| Value Bounds | Past 64 bits / When 64 bits are not enough | 4 | 7 | |
| NumPy Integration | opening | 6 | 7 | no reason to use PyCauset |
| NumPy Integration | From NumPy to PyCauset | 6 | 6 | dtype rules wall |
| NumPy Integration | Structure from an array | 6 | 6 | causal matrix unexplained (a plain clause added after) |
| NumPy Integration | From PyCauset to NumPy | 6 | 7 | |
| NumPy Integration | The size guard | 6 | 6 | demo tripped nothing (now it does; advice moved first after) |
| NumPy Integration | NumPy files | 5 | 7 | duplicated Saving and Loading (cut to one example and a link) |
| Storage and Memory | RAM or file | 6 | 7 | three terms at once |
| Storage and Memory | Settings | 6 | 5 | reference table in a guide |
| Storage and Memory | Matrices larger than RAM | 6 | 6 | LAPACK internals (cut after) |
| Storage and Memory | A causal set of a million / The same code at any size | 5 | 7 | |
| Storage and Memory | Temporary files | 6 | 7 | |
| Storage and Memory | Keeping the machine usable | 6 | 6 | |
| Storage and Memory | NumPy exports need RAM | 7 | 6 | duplicate of NumPy Integration (cut to two lines after) |
| Storage and Memory | Several processes | 5 | 6 | |
| Storage and Memory | The memory pool | 5 | (cut) | already in the settings table |
| Storage and Memory | Seeing what a call did | 6 | 6 | no example |
| Lazy Evaluation | Why it pays | 6 | (r5) | no numbers; causal matrix undefined |
| Lazy Evaluation | Views of a causal matrix | 5 | (r5) | jargon, weak demo |
| Lazy Evaluation | Products | 5 | (r5) | 65,536 threshold, clever sums |
| Lazy Evaluation | What is not lazy | 6 | (r5) | |
| Saving and Loading | What a file keeps | 7 | (r5) | causal example (cut) |
| Saving and Loading | Causal sets | 6 | (r5) | hard sentence about edited sets |
| Saving and Loading | Block matrices | 5 | (r5) | internals (cut to a paragraph) |

## Round 3

Judges: G (default persona: Causal Sets, Analyzing, Pauli-Jordan, as re-judges of round 2), H
(NumPy power user: Linear Algebra Operations, Vector Guide, NxM Support). Re-judge I (default
persona: Linear Algebra, Vector Guide). Note on noise: sections that were not changed moved by
up to 2 points between judges (Linear Algebra "Size" 8 to 6), so a 1-point move means little.

| page | section | before | after | main complaint (before; after) |
|---|---|---|---|---|
| Causal Sets | opening | 9 (r2 physics) | 7 | thin "why"; sprinkling named late (moved up after) |
| Causal Sets | Sprinkling, density, seeds, coordinates | 7-8 | 6 | physics-heavy for this persona |
| Causal Sets | The causal matrix | 7 | 8 | |
| Causal Sets | Large causal sets | 6 | 6 | n^2/16 vs one bit per pair (explained after) |
| Analyzing | Interval abundances | 6 | 6 | name-dropping (action explained in a clause after) |
| Analyzing | Estimating the dimension | 8 | 8 | doubled parentheses (fixed) |
| Analyzing | Checking an order | 7 | 6 | |
| Pauli-Jordan | opening | 6 (r2 physics) | 4 | five physics terms, nothing for a non-physicist (plain first sentence added) |
| Pauli-Jordan | Build it | 7 | 4 | formulas before code (kept: the physics reader needs them) |
| Pauli-Jordan | The whole spectrum | 8 | 6 | "45.65 = 600/4 pi" is off by 5% (claim restated as "within a few percent", checked for k = 2..10 at n = 600 and 2000) |
| Pauli-Jordan | Largest eigenpairs | 6 | 6 | |
| Pauli-Jordan | Antisymmetric / other solvers | 5 | 4 | "rarely needed" (cut to a paragraph and a link) |
| Linear Algebra | opening | 6 | 6 | no payoff for keeping structure (added after) |
| Linear Algebra | What a product returns | 6 | 6 | no "so what" (rewritten after) |
| Linear Algebra | Exact integer products | 8 | 9 | |
| Linear Algebra | Products are lazy | 5 | 6 | |
| Linear Algebra | Element-wise | 6 | 7 | |
| Linear Algebra | Bitwise logic | 5 | 6 | no motivation |
| Linear Algebra | Inverse and determinant | 6 | 7 | scaled IdentityMatrix looked wrong (explained after) |
| Linear Algebra | Eigenvalues | 6 | 7 | |
| Linear Algebra | Top k | 6 | 7 | causal-set setup for a generic point |
| Linear Algebra | Skew-symmetric | 4 | 6 | |
| Linear Algebra | Dtypes and precision | 6 | 7 | run-on (now a table) |
| Linear Algebra | Where NumPy's functions are | 7 | 9 | |
| Vector Guide | opening | 7 | 9 | |
| Vector Guide | Unit vectors | 6 | 6 | no use shown (M.dot(u) picks a column, added after) |
| Vector Guide | Rows: v.T | 5 | 8 | |
| Vector Guide | See also | 5 | 7 | |
| NxM Support | all sections | 7-8 | | not rewritten |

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
