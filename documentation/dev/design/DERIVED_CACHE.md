# Derived-value cache (maintainer request, session 8)

> "If you've got a giga matrix you've spent hours calculating the determinant of, it would be
> awesome if it was just stored alongside it ... BUT the second an object is changed ... it
> must be discarded. Should survive through lazy scalings though."

**Status (session 9):** D.1, D.2 (scalars, eigvals / eigvalsh), D.3 built
(`include/pycauset/math/DerivedCache.hpp`; tests `tests/engine/test_derived_cache.py`).
Deviation from the design below, deliberately: entries are keyed on the exact view instead of
derived through the view rules, so a hit is bit-identical to recomputation. D.4 (matrix-valued
results) is built (session 10, below: "Large results"); D.5 (closures as expression nodes) is open.
Also kept (the shared-layer audit, 2026-12-24): the top-k solvers' answers (`eig_topk`: eigvals /
eigvalsh / eig / eigh with k, eigvals_skew / eig_skew; `eigvals_arnoldi`), keyed by k, m, the
tolerance and values-or-vectors; a causal triangle's chain ranks ("ranks"); pinv (with inv's algebra).

**L4, derived-value algebra (session 12, maintainer decision 3: allowed, within a few roundings,
whenever deriving is cheaper):** the view rules of the table below are back, as a second
lookup after the exact key misses (`include/pycauset/math/DerivedAlgebra.hpp`). Each computed
answer also leaves a record under a key that names the storage, the quantity and its
parameters as seen by the storage (ord 1 / inf swapped for a transposed view), the dtype class
and the structure; any view of the storage, m = r * op(m0), then derives its answer from the
record: sum / trace, det, slogdet, norms, matrix_rank (default tolerance), eigvals, eigvalsh
(real r; a transposition only for symmetric / Hermitian / diagonal / identity classes),
svdvals, inv and pinv (an O(1) view of the cached inverse). The derived answer is stored under the
view's own key, so the view answers the same bits from then on; a transposition alone is exact.
float64 and complex128 share records; float16 / float32 / their complex dtypes only by a factor
of +-1 (a multiple's values are rounded to the storage's precision; catalog 121); integer and
bool views share by transposition only,
except for the quantities LAPACK computes in float64 (all but sums and inv) when the view's
values are exactly k times a 0 / +-1 pattern (closures, cast views) or k = 1: eigvals(C - C^T)
answers eigvals(0.5j * (C - C^T)). A float64 / complex128 factor other than +-1 derives only
where it keeps every stored value finite and normal for both views (the storage's smallest and
largest magnitudes, one scan a version kept with the storage; sum and trace only where it is
kept): with sum(A) = 0 cached, sum(1e308 * A) of [[3, 2], [0, -5]] (values inf, -inf) was 0
for NumPy's nan (catalog 186). Records are not saved with files. det(k A) with k^n beyond
double range keeps the exponent apart. Tests: `test_L4_*` in tests/engine/test_derived_cache.py.
The value range (`extremes`, the integer dtype rule's input) of an integer or bool transpose is
kept under the untransposed view's key (the same values). An operation that reads an integer
operand whole and needs its range (the bounded dtype of a product, sum or map) measures it on
that read instead of a scan first (`measured`, `MeasuredReads`: Reductions.hpp; the value reader
`values::Reader` adds what it hands a kernel, the packed matrix-vector kernel the logical range
of the stored rows it read (587); kept once every value was handed out); it computes
in NumPy's dtype, which the rule never narrows, and again wider only where the values need it.
A lazy integer sum whose dtype would take that scan is computed now (catalog 557 / 558 / 562).

Replaces the removed Python cache (F-081: invalidated on `.set()` only, so `M[0,0] = 100`
left `sum` and `det` stale; propagated values through `+` without computing them). The
rule in CLAUDE.md becomes: no result caching outside this mechanism.

## Invariants
1. A cached answer equals what recomputation would return now (up to the rounding of the
   view rule in 4, which is documented). Never an answer for different data.
2. Invalidate before mutate: storage is marked changed before any byte can change.
3. Properties, sampling and guesses never fill the cache; only an engine computation does.

## Design
- **Owner:** the shared storage (the mapper that every view of the same payload holds), not
  the view object. It carries a `uint64 version` and a `DerivedCache` map
  `(quantity, params) -> value`.
- **Invalidation:** every path that can change bytes bumps `version` and clears the map:
  typed `set`, `fill`, `set_identity`, setitem, NumPy import into an existing object,
  `_debug_fill`, and every non-const access to the storage (`data()`, the mapper's raw
  pointer). Conservative on purpose: a non-const `data()` call invalidates even if nothing
  is written. A write through a view (`m.T[0, 1] = x`) changes the shared storage, so every
  view of it loses the cache.
- **Keyed on stored values:** the cache holds the quantity of the stored matrix S (no view).
  A view A = s · conj?(S) · transpose? derives its answer from the entry:

  | quantity | view rule | exactness |
  |---|---|---|
  | slogdet / det | logabs + n log abs(s); sign · (s/abs(s))^n, conjugated if conj | rounding of one multiply |
  | trace, sum | s · value (conj) | rounding of one multiply |
  | eigvals, eigvalsh | s · λ (conj); eigvalsh: sorted, sign flip reverses order; a transposition only for symmetric / Hermitian / diagonal / identity classes (catalog 152) | per-element multiply |
  | svdvals, norm 2 / fro / nuc / 1 / inf | abs(s) · value (1 and inf swap under transpose) | per-element multiply |
  | matrix_rank, cond | unchanged for s ≠ 0 | exact |

  Integer views (exact factor k) use the same rules in the result dtype. A window view
  (`m[1:4, 2:6]`) is a different matrix: no cache. Lazy closures (`A + A.T`) get their own
  entry keyed on the operands' versions (later step).
- **Persistence (as built, D.3):** `pc.save` writes the storage's entries into the container's
  `derived` metadata entry, with `derived_engine` (the build that computed them); `pc.load`
  imports them only into the same build (review 3.9 C-3). A loaded file is mapped
  copy-on-write (F-093): a write never reaches the file, it only bumps the loaded storage's
  version, which drops the imported entries. So no in-place metadata rewrite is needed and no
  crash window exists. (The first design rewrote the metadata in place with a
  `payload_version` before the first write; superseded by F-093.)
- **Large results** (inverse, eigenvectors, SVD factors, Cholesky / QR / LU factors, and the
  eigenvalue / singular value vectors): stored as extra payload sections of the same container,
  step D.4 (as built, session 10). No format version bump: the metadata map gains
  `derived_objects` (key, held form "M" / "V" / "VM" / "MM" / "VMM" / "MVM", or "E" for a
  relation held as lists, the links: two parts, ptr and cols; and per part its
  offset, length, checksum, structure, dtype, shape and view), which older readers ignore. Each
  part is mapped copy-on-write like the payload and trusted only when its checksum matches.

## Known limits
- A process that modifies the payload file without PyCauset (another program mapping it)
  is detected: the file carries a 64-bit checksum of the payload beside its derived values,
  and the first lookup (or save) of a loaded value reads the payload once against it and drops
  them on a mismatch, with a warning (review 3.9 C-3). Load itself reads none of the payload
  (E6e: a 2 GB file loaded in 1.2 s for that read alone): the entries wait on a
  `MemoryMapper::CacheCheck`, run once, outside the cache's lock. Sections wait on their own. An edit to the file *after* it
  was loaded (the mapping is copy-on-write) is not seen; that is an edit to a file under a
  running reader, outside PyCauset's contract.
- Derived view answers are one multiply away from recomputation (floating rounding);
  powers of two are exact. If bit-identical results are required, the view rule can be
  restricted to exact factors.

## Steps (PLAN phase D)
- D.1 C++ storage version counter + invalidation on every mutable path; a test that walks
  every binding that writes and asserts the version moved (the atlas can enumerate them).
- D.2 Cache map on storage; entries for slogdet/det, trace, sum, norms, rank, eigvals,
  eigvalsh, svdvals; the view rules above in one place (next to ViewValue.hpp).
- D.3 Persistence: `derived` metadata + invalidate-before-mutate on mapped files.
- D.4 Matrix-valued results as container sections.
- D.5 Closures and expression nodes (with phase L).
- Gates: the atlas runs every cached op twice (cold, warm) and after a mutation, and checks
  all three against NumPy; a crash-injection test for D.3.
