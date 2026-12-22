# Pauli-Jordan spectra: the real skew solver, spectra past RAM, the vacuum, entanglement (design)

R2.md §0 groups F (the real skew-symmetric Pauli-Jordan solver, the full spectrum beyond RAM) and
H (the Sorkin-Johnston vacuum, entanglement entropy). **Design only.** Nothing here is built
before the operator families are migrated and their old code deleted (the R2 rule). The physics
fields page (`experimental/physics/docs/plans/R2_FIELDS_PHYSICS.md`) says *what* the physicist
calls. This page says how the engine computes it: four features on **one** primitive (a real
antisymmetric eigensolver) and **one** rule (a function of iΔ's eigenvalues).

## 1. The identities everything rests on

iΔ = i·D with D real antisymmetric (2D: D = ½(C − Cᵀ); 4D: D = a(L − Lᵀ); massive: D = K_R − K_Rᵀ,
FIELDS_ON_RELATIONS.md). Each of the following was checked numerically (a throwaway script on a
2D sprinkle, n = 300: every route equal to NumPy's complex `eigh` to 1e-13):

1. **D's eigenvalues come in pairs ±iσ, with real vectors x ± iy.** Householder reduction of D
   in real arithmetic gives a skew tridiagonal T = QᵀDQ (zero diagonal, off-diagonal e). The σ are
   the singular values of the bidiagonal B with diagonal e₁, e₃, e₅, ... and superdiagonal e₂,
   e₄, ...; the vectors are Q applied to B's interleaved singular vectors.
2. **Any function of iΔ splits into a real even part and a real odd part.** For pairs
   (σ, x, y) with orthonormal x, y:
   f(iΔ) = Σ ½(f(σ) + f(−σ))(xxᵀ + yyᵀ) + i Σ ½(f(σ) − f(−σ))(yxᵀ − xyᵀ),
   which is a real symmetric matrix plus i times a real antisymmetric one. Neither part needs
   complex storage.
3. **The SJ Wightman function** is f = positive part: W = ½(|iΔ| + iΔ), with |iΔ| = (DᵀD)^½ real
   symmetric. So W = R + ½iΔ, where R = ½|iΔ| is the only new matrix.
4. **Entanglement entropy** (Sorkin and Yazdi, arXiv:1611.10281): restrict W and iΔ to a
   region A, then solve W v = λ iΔ v on the range of iΔ_A. Then S = Σ λ ln|λ|. With W = R + ½iΔ this
   becomes R_A v = μ iΔ_A v, where μ = λ − ½. For v = R_A^{-½} w this is the eigenproblem of the
   **real antisymmetric** K = R_A^{-½} D_A R_A^{-½}: its pairs ±iκ give μ = ±1/κ. That is the same
   solver as 1, on a matrix the size of A's truncated range.

So one real antisymmetric eigensolver (dense in RAM, block Krylov out of core) and a map over the
eigenvalues produce all four features. None of them needs its own kernel.

## 2. The real skew solver (group F)

**Built (L7, 2026-12-22):** `eigvals_skew`, `eig_skew` and the dense route of the top-k
`eigvalsh(iD, k)` / `eigh(iD, k)` run the real solver below (`SkewEigen.hpp`, also the Krylov
solver's projected problem). Measured on 4 cores against the complex route it replaced (runs
20261222T032519Z old, 033533Z new): values n = 1,000 / 2,000 / 4,000 0.15 / 0.83 / 5.93 s ->
0.12 / 0.61 / 4.04 s (1.5x); with vectors 0.48 / 3.25 / 32.95 s -> 0.22 / 1.19 / 7.01 s (4.7x at
4,000, 0.19x NumPy's `eigh(-1j * A)`). The values are bound by the reduction's `dgemv` half (as
`dsytrd`'s). Plain `eigvalsh(iD)` / `eigh(iD)` keep `zheevd` (NumPy's results and layout).
Before: an n × n complex copy (16 n² bytes, on top of the 8 n² byte real copy) into `zheevd`
(`skew_hermitian_solve`, CpuIterative.cpp). R1.md §7 estimated "~2x" for a real route. ELPA's
skew route measured up to 3.67x over ScaLAPACK's complex route (Penke, Marek, Vömel and Benner,
arXiv:1912.04062).

**Design:**
- **Reduction:** a blocked skew Householder tridiagonalisation, written once over our BLAS. It
  follows the structure of `dsytrd` (a panel, then the rank-2b update A − VWᵀ + WVᵀ, as two
  `dgemm` or one `dgemmt`). LAPACK has no skew routine. Vendoring ELPA (MPI, LGPL) or PFAPACK
  (Fortran) costs more than it saves for a single routine. It costs about 4/3 n³ real flops,
  against `zhetrd`'s complex 4/3 n³ (about 4x the real work), and n² doubles of memory, a third of
  today's peak.
- **Tridiagonal:** σ from `dbdsdc` (divide and conquer, with vectors) or `dbdsqr`, both
  O(n²) for values.
- **Vectors:** B's singular vectors interleaved, then Q applied (`dormtr`'s blocked form;
  real `dgemm`). Orthonormal within repeated σ by construction. `zheevd`'s guarantee, which the
  SJ vacuum needs (the comment on `skew_hermitian_solve`), is kept.
- **Entry:** no new public function. The eigen entry routes by **pattern** (OPERATOR_LAYER.md
  §3.2), not by name: an operand whose pattern is Mirror(−1) over a real dtype, with a purely
  imaginary view factor (the lazy `0.5j * (C - C.T)`, a `SKEW_HERMITIAN` class times i), goes to
  this solver. A real `ANTISYMMETRIC` operand goes there directly. `eigvals_skew` and `eig_skew`
  become names for the same entry, or go (CODE_REVIEW python-16). Results keep today's dtypes,
  and the order is `skew_order`'s.
- **Zero values:** odd n, and C − Cᵀ's rank deficiency, give exact zeros. `dbdsdc` returns them
  as zero singular values. They take no pair partner and are reported once.
- **Gate:** the complex route on the eigen atlas cells (values to 1e-12 relative to the largest,
  vectors as projectors); time and peak memory at n = 4,000, 10,000 and 20,000 against
  `zheevd` and NumPy. Expected 2-4x, measured before it is claimed.

## 3. Spectra past RAM (group F, R2.md §1a "to decide")

What physicists use past RAM, and which route serves it:

| need | route | cost |
|---|---|---|
| top k pairs (the SJ modes, the truncation, the "knee") | the block Krylov-Schur solver on D's block product (built) | ~15 passes for k ≤ 20; k ≈ 200 measured at 87 s, n = 10⁵ in RAM (catalog 463) |
| many pairs: everything above a cutoff, k up to ~10⁴ | **Chebyshev-filtered subspace iteration** (ChFSI, Zhou and Saad 2007) on the same block product; the filter is a polynomial in DᵀD that damps σ < cutoff | degree × outer iterations block passes; each pass carries k + guard vectors (a "wide product", R2.md §3 "wider blocks") |
| the spectral density, the knee's position, eigenvalue counts in a window | **stochastic Lanczos quadrature** (Ubaru, Chen and Saad 2017) or the kernel polynomial method (Weiße et al. 2006): w random probes, m Lanczos (or Chebyshev) steps on DᵀD | m passes per w probes: m = 100, w = 8 is 100 passes (n = 10⁶ on stored bits, Windows: ~30 min; 2D from points: seconds) |
| every eigenvalue and vector for n ≈ 10⁵-2·10⁵ | out-of-core two-stage dense: tile band reduction streamed from disk, band to tridiagonal in RAM, §2 from there | 4/3 n³ flops (n = 2·10⁵: ~10 h at 300 GFLOP/s) and 320 GB of disk for D; vectors 2x more |

**Recommendation:** build the density (SLQ) and ChFSI. They are compositions of what exists:
the block product, a small dense eigensolve of the projected matrix, fixed SplitMix64 probes so
the answer does not depend on the machine. They work for any n and any representation, the 2D
sweep included. The out-of-core dense solver is a large new code path whose only user would be
someone who wants *all* vectors at 10⁵. The SJ and entropy work does not: it truncates to the
modes above a cutoff (~√N of N in Sorkin and Yazdi's 2D study), which ChFSI serves. Decide the
dense solver only if a workload asks for it. **Maintainer's decision.**

An exact count of eigenvalues in a window would need an LDLᵀ inertia (shift and factor), which
has no out-of-core form here. The density's counts are estimates with stated error bars, so they
may warn and never decide a value (CLAUDE.md).

## 4. Spectral maps: the SJ vacuum and truncation (group H)

**One rule, not three functions.** `pc.spectral_map(iD, f, cutoff=...)` (a working name), with
`wightman`, `abs` and `truncate` as declarations of f:
- f is declared as data, like an element-wise map's algebra (Pattern.hpp `Algebra`): its values
  on σ and −σ. The result class follows from identity 2: an even f gives `SYMMETRIC` real, an odd
  f gives `ANTISYMMETRIC` × i, a general f gives the lazy sum of the two.
- **Rank-k results are factored, not dense.** With a cutoff, f(iΔ) = X S Xᵀ (+ i X A Xᵀ), where X
  is n × 2k real, from the pairs above the cutoff. It is held as a lazy product of three factors
  (LAZY.md) and is never n², so it fits out of core at any n the top-k solver reaches. Its
  products cost two thin `dgemm`s. A dense form comes only by `materialize`, under the usual
  memory check.
- **Source of the pairs:** §2 below the RAM limit, ChFSI or block Krylov above it, picked by
  cutoff and size. Every route gives the same pairs up to the solvers' tolerance, which the
  result states. Unlike the order layer, these routes are not bit-identical, so the size rule is
  a fixed function of (n, k, free memory) and the choice is announced and logged.
- **The vacuum's ingredients are cached** as derived values of D's storage: the pairs (σ, x, y),
  keyed by cutoff. A second `wightman` at another region or cutoff costs no passes.

## 5. Entanglement entropy (group H)

`S(A)` for a region A of a set (a subset, or `c.restrict` of an interval), as a composition:
1. Pairs of D above the first cutoff (§4). Then X_A = the rows of X at A (Gather.hpp, a row
   selection).
2. The truncated W_A and iΔ_A are X_A S X_Aᵀ forms with at most 2k columns. **No |A| × |A| matrix
   is formed.** A thin QR of X_A gives the small 2k × 2k problem.
3. The second truncation (Sorkin and Yazdi: by the spectrum of the restricted iΔ_A), then
   identity 4: one real antisymmetric dense solve of size ≤ 2k, then S = Σ λ ln|λ| over
   μ = ±1/κ.
4. Some studies (arXiv:2008.07697, the de Sitter horizon) truncate the *untruncated* restriction
   D_A instead. That is a top-k of `restrict(D, A)` (the restriction family, then §3), the same
   composition with a different first step. Both are offered by an argument that names the
   prescription, never a guess.

Cost: one top-k (or ChFSI) of D, then O(|A| k²) dense work. A sweep over many regions reuses step
1. Mutual information is three calls.

## 6. What this adds, and what it does not

- New code: the skew tridiagonalisation and its back-transform (§2); a block Lanczos / Chebyshev
  driver beside the block Krylov solver, sharing its products, start vectors and checks (§3);
  the spectral-map entry with its declared f, which writes the lazy factor result (§4).
- **Not** added: a kernel per physics quantity, a dtype switch (everything is float64 real; a
  complex result is a view factor i on a real part), a second eigen entry, or an n² temporary
  past RAM.
- Open: whether the factored result is a class of its own (a `LowRank` structure the reader
  reads tile by tile) or only a lazy product. Decide it with LAZY.md's owner when §4 is built.

## References

Penke, Marek, Vömel, Benner, *High performance solution of skew-symmetric eigenvalue problems*,
arXiv:1912.04062. Sorkin and Yazdi, *Entanglement entropy in causal set theory*,
arXiv:1611.10281. Surya, Nomaan X and Yazdi, *Entanglement entropy of causal set de Sitter
horizons*, arXiv:2008.07697. Ubaru, Chen and Saad, *Fast estimation of tr(f(A)) via stochastic
Lanczos quadrature* (SIMAX 2017). Weiße, Wellein, Alvermann and Fehske, *The kernel polynomial
method* (Rev. Mod. Phys. 2006). Zhou and Saad, *Chebyshev-filtered subspace iteration* (2007).
Afshordi, Aslanpour and Sorkin, *A distinguished vacuum state for a quantum field in a curved
spacetime* (2012).
