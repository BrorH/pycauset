# Fields on relations: 4D links from coordinates, propagators, the d'Alembertian (design)

R2.md §0 groups D (links from coordinates in 4D, the Benincasa-Dowker operator) and H
(propagators, the d'Alembertian). **Design only.** Nothing here is built before the operator
families are migrated and their old code deleted (the R2 rule). Everything below is a relation
held by the order layer (Order Layer.md) plus its families. There is one new family (a
triangular solve) and one new capability use (cell witnesses). There is no kernel per physics
quantity. The spectra these operators feed are in SKEW_SPECTRA.md.

## 1. The operators, written as relations

| quantity | form | relation(s) | source |
|---|---|---|---|
| 2D massless K_R | ½ C | C | Johnston, arXiv:1010.5514 §3.6 |
| 2D massive K_R | ½ C (I + (m²/2ρ) C)⁻¹ | C | same |
| 4D massless K_R | a L, a = √ρ / (2π√6) | L (links) | §3.8 |
| 4D massive K_R | a L (I + (a m²/ρ) L)⁻¹ | L | same (b = −m²/ρ); conventions pinned by test, R2_FIELDS_PHYSICS.md §3 |
| advanced K_A, Pauli-Jordan iΔ | K_Rᵀ; i(K_R − K_Rᵀ) | as above | |
| BDG d'Alembertian, local | (1/ℓ²)(α I + β Σᵢ cᵢ Lᵢᵀ); 2D α = −2, β = 4, c = (1, −2, 1); 4D α = −4/√6, β = 4/√6, c = (1, −9, 16, −8) | the layer relations Lᵢ (pairs whose interval holds i − 1 elements) | Glaser, arXiv:1305.2588 eqs. 1-2 |
| BDG, nonlocal (smeared, ε) | the same with a weight f(n, ε) on every related pair, n the interval size | C with the interval sizes | Benincasa and Dowker 2010; arXiv:1510.04656 |
| retarded Green function of B | B⁻¹ | the layer relations | |

All of them have the shape **s · R (I + βR)⁻¹** or **α I + Σ cᵢ Rᵢ**, with R strictly upper
triangular in natural labelling (a relation). So two operations cover the table:
- **products** with a relation, or with an integer combination of relations (built, the
  products family). The coefficients cᵢ are integers, so Σ cᵢ Rᵢ x stays in the count and fixed
  domains, and α, β, s, ℓ are one scaling at the lowering edge.
- **a triangular solve** (I + βR)⁻¹ X (new, §2).

## 2. The solve family (new)

The question: given a strict relation R, a real β, and an n × w block X, find Y with
(I + βR) Y = X, or (I + βRᵀ) Y = X.

- **Schedule:** label order, backwards for R and forwards for Rᵀ. The ranks family's schedule
  is the same, run in the other direction for R. Blocked as a back-substitution: for the
  row block B (from the last), Y_B = X_B − β R_{B,>B} Y_{>B} (a products tile over the rows
  already finished, any order inside), then the diagonal block solved row by row.
  Rᵀ runs forwards with the scatter form. One pass over the relation per w columns.
  Out of core, the stored bits are read back to front (`RowSource` needs a reverse source; the
  explicit-read route is unchanged).
- **Exactness (invariant 3):** every row's sum Σⱼ R_ij Y_j is formed in the fixed domain and
  rounded once: y_i = fl(x_i − β·S_i). Each y_i depends only on the exact sum of already-rounded
  values, so by induction the result is independent of tiles, threads and representation, as
  the families require. It is not the exact rational solution. The one rounding per element is
  the definition, tested against a plain serial loop.
- **Stability:** for the physical β > 0 the series is alternating. The longest chain bounds the
  recursion depth, so it terminates, but the terms of the Neumann series grow combinatorially.
  The solve is backward stable. The series is not offered as a route.
- **Uses:** massive propagators (products K_R X = s R Y), B⁻¹, and the massive iΔ as an operator
  for the eigensolvers: each block product is one backward solve, one forward solve, and a
  subtraction. That is two passes against one for the massless case, and no n² matrix.
- **Never materialised by default.** K_R is a dense n²/2 float triangle with no structure.
  `materialize` (n/w solves) exists under the memory check. A propagator's single column or
  row is one solve with a unit vector.

This is the first operator the engine needs as a composition (solve, product, scale,
difference). R2.md §5 asks for the operator layer's shape. The proposal is an **engine-only
operator expression** (nodes: relation product, solve, scale, sum, transpose) that evaluates a
block of vectors, which the block Krylov solver already accepts through
`matrix_block_multiply`. Whether Python sees it is decided with the GPU question, as
OPERATOR_LAYER.md §7.3 says.

## 3. The d'Alembertian

- **Local BDG:** the layer relations L₁..L₄ come from the intervals family (built, M5: edges up to
  a bound, a derived value). B φ is one products call per layer, with the integer weights
  summed in the count or fixed domain and α, β / ℓ² at the edge. The product with B itself is
  the "Benincasa-Dowker operator" R2.md §0 D already names: build it as a weighted sum of
  relations, not as its own kernel.
- **Nonlocal (ε):** the weight of a related pair depends on its interval size n. Computing n for
  every related pair costs O(R · n / 64) bit operations (n³-ish), so the design offers the
  layers up to a **user-given** kmax (an argument, never a hidden truncation) with the remainder
  bounded and reported. Whether f(n, ε) decays fast enough for a practical kmax is the first
  measurement.
- **Spectrum:** B is triangular with constant diagonal α, so its eigenvalues are trivial. Work in
  the literature uses B + Bᵀ, B's singular values, or B⁻¹ (§2). These are SKEW_SPECTRA.md's
  solvers on the composed operator, not new solvers.
- **Bit-packed:** the layers are edges (sparse lists), so B never touches the n² bits after the
  intervals family has run once.

## 4. Links from coordinates in 4D

**Why it matters:** the 4D Pauli-Jordan operator, both K_R forms in 4D, and the 4D BDG layer
L₁ are all products with L. Today the links of a points-backed set are built by the reduction
family over stored bits, which the planner builds first. At n = 10⁶ that is 62.5 GB of bits and
"hours to days" (R2.md §3). In 4D, links are not local: a point has links along the whole light
cone (Bombelli, Henson and Sorkin 2006: unbounded valency), so no fixed radius search is exact.

**Built instead (workstream 7, item 8): the probe.** The measurement came first, with a
prototype of two routes (`benchmarks/links_4d.cpp`, same edges checked): the reduction's walk over
bits, and the same walk with the cover asked of the pair test, each row made once and the links
found so far tested oldest first (an early link has the largest future, so a point inside the cone
is answered after about a dozen pair tests; only the links and the near-cone points meet the whole
list). The second needs no bits and grows about as n^2.1 against n^2.6 for bits plus walk, so it is
the route from 2^16 elements (Order Layer.md, "The planner"; numbers from
`benchmarks/links_large.py`: 4D n = 2 x 10^5 in 25.9 s and 0.7 GB against 57.7 s and 5.6 GB). It is
still O(n^2) pair tests (every row once): at n = 10^6 about 13 minutes extrapolated on 4 cores, no
longer "hours to days" nor 62.5 GB. Grouping the links by direction (box bounds per group) cut the
pair tests 15-25x in the prototype but not the time: the per-candidate group scan cost more than the
tests it saved. The cell witnesses below remain the way past O(n^2), not built.

**Design (not built): cell witnesses, as a composition of existing pieces.**
1. **Cells:** group the time-sorted points into cells (M6's cell tiles, issue #13) with box bounds
   from the space (`box_relation`: empty, full or unknown, conservative).
2. **Cell relation:** F, a bit matrix over m cells, with F[P, Q] = 1 when every point of P
   precedes every point of Q (box "full"), and E, the nonempty cells.
3. **Witnessed cell pairs:** (X, Y) is *witnessed* when some nonempty Z has F[X, Z] and F[Z, Y].
   Then every pair (x ∈ X, y ∈ Y) has a point between them, so none is a link. That is the
   boolean product F · diag(E) · F, the bit-products family on an m × m relation (m ≈ n / 64 to
   n / 1,024).
4. **Candidates:** cell pairs that are related or unknown and not witnessed. Only those run the
   reduction family's exact test, restricted (restriction family) to the cells that can hold a
   witness for them. Every surviving pair still gets the exact answer from its own interval, so
   the result equals the stored-bits route bit for bit (invariant 1). The cells only skip work.
5. **Output:** the links as an edges relation (built representation), a derived value, saved
   with the set when the "saved link lists" item lands.

Expected cost: the candidates are the shell near each light cone that the cell size does not
resolve, plus the links themselves. Their count against cell size and n is **the measurement
that decides** whether this beats bits. Run it at n = 10⁵ and 10⁶ in a 4D diamond before any
engine code (R2.md lets measurements run early). If the shell dominates, the fallback is the
planner's existing rule: bits built once, announced. 2D needs none of this: links are maximal
dominance pairs, a sweep (M5's leftover).

## 5. Order of work, once the families are migrated

1. The solve family (§2) with its exact tests. It unlocks every massive propagator and B⁻¹.
2. The weighted relation sum and local BDG (§3) on the existing intervals family.
3. The engine operator expression (§2, last paragraph), so the eigensolvers take massive iΔ and
   B + Bᵀ.
4. 4D links from coordinates (§4): the measurement first, then the code only if it wins.
5. Nonlocal BDG after its kmax measurement.

Each step deletes what it replaces: `compute_k` (K = C(aI + C)⁻¹) becomes a call of step 1's
solve, and `pauli_jordan`'s 4D branch reads the links of step 4 when they exist. Net line delta
and benchmarks (bits included) as for any migration.

## References

Johnston, *Quantum fields on causal sets* (thesis), arXiv:1010.5514. Glaser, *Causal set
d'Alembertians for various dimensions*, arXiv:1305.2588. Benincasa and Dowker, *The scalar
curvature of a causal set* (PRL 2010). Belenchia, Benincasa, Dowker, *The continuum limit of a
4-dimensional causal set scalar d'Alembertian*, arXiv:1510.04656. Bombelli, Henson and Sorkin,
*Discreteness without symmetry breaking: a theorem* (2006).
