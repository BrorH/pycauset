# Points or bits: should a sprinkled causal set store only its coordinates?

The maintainer's question (2026-12-13): "on average, will we generally win by storing only the
coordinates when a set is sprinkled in a (reasonably) arbitrary spacetime?" This page answers it
from measurements, states what was estimated rather than measured, and recommends a policy.
Background: review/R2.md §2-§3, review/features/CAUSAL_SETS_R2.md.

## 1. The answer

**Store the points always. Keep the bits only as a derived value, built when the work needs them
and they fit. Whether the points alone are faster depends on three things: the dimension, how
many passes the work makes over the order, and how expensive the spacetime's pair test is.**

| | storage | one-pass work (relation count, one row) | many-pass work (top-k eigenvalues: ~15 passes) | links, intervals (all relations, random access) |
|---|---|---|---|---|
| **2D, any spacetime with null coordinates** | points (n vs n^2) | points | **points, 30-40x faster a pass** | points (sweeps) |
| **3D / 4D, closed-form pair test** (Minkowski, conformally flat, de Sitter, periodic) | points | **points** (no file to write) | **bits while they fit on the disk** (n >~ 30,000): a pass from the points is 5-8x slower on a CPU | **bits** |
| **3D / 4D, beyond the disk** (n >~ 2-3 x 10^6 in 4D) | points | points | points (the only option on a CPU; a GPU estimated ~50-100x faster) | open research (R2.md §3) |
| **no closed-form test** (Schwarzschild in 4D, a generic metric) | points + bits | bits | bits | bits |

So "on average" the points win the storage outright, and in 2D they win everything. In 3D and
up on a CPU they win small sets (below ~30,000 a pass from the points is as fast as one from the
bits), one-off work and sizes the disk cannot hold. Repeated work on large sets (the
eigensolvers, links) runs ~4-5x faster end to end from the bits as long as they fit: a pass
from the points costs 5-8x a pass over the bits. With a spacetime whose pair test has no closed
form, the points lose by four or more orders of magnitude a pass.

## 2. Measurements

This VM: 4 cores (AVX2), 15 GB RAM, a virtual disk reading 3.9 GB/s (direct I/O). Minkowski
diamond, seed 1, one 4-wide block product of C - C^T (the eigensolvers' operator) unless noted.
Script: `benchmarks/points_vs_bits.py`. "Sprinkle" is the time to draw the points and write all
the bits (in RAM below 1 GiB, to a file above): it is the cost of testing every pair once.

### 2.1 In RAM

| d | n | relations | sprinkle | stored pass | points pass (C - C^T) | points pass (C) | points / stored |
|---|---|---|---|---|---|---|---|
| 2 | 20,000 | 49% | 0.03 s | 0.16 s | 0.0045 s | 0.0025 s | **0.03** |
| 2 | 50,000 | 50% | 0.17 s | 0.21 s | 0.0087 s | 0.0042 s | **0.04** |
| 2 | 100,000 | 50% | 0.66 s | 0.77 s | 0.026 s | 0.011 s | **0.03** |
| 3 | 20,000 | 23% | 0.04 s | 0.11 s | 0.081 s | 0.058 s | **0.7** |
| 3 | 50,000 | 23% | 0.24 s | 0.13 s | 0.51 s | 0.40 s | 3.9 |
| 3 | 100,000 | 23% | 1.27 s | 0.53 s | 3.06 s | 1.71 s | 5.8 |
| 4 | 20,000 | 10% | 0.06 s | 0.08 s | 0.065 s | 0.052 s | **0.8** |
| 4 | 50,000 | 10% | 0.33 s | 0.10 s | 0.50 s | 0.34 s | 4.8 |
| 4 | 100,000 | 10% | 1.47 s | 0.37 s | 2.27 s | 1.80 s | 6.1 |

2D: the sweep (O(n log n)) against reading n^2 / 16 bytes. 3D and 4D: each block of 64 rows is
tested into bits by the sprinkler's own kernel and then visited by column tiles, as the stored
pass visits its bits. Its cost is therefore about the sprinkle's test time plus the stored
pass's own work. A first version, which tested one pair at a time and summed as it went, was
~30x slower than the stored pass; this one is 5-6x at n = 10^5.

### 2.2 Bigger, from a file (4D, n = 300,000, 5.6 GB of bits)

| | time |
|---|---|
| sprinkle, the bits written to a file | 32 s |
| stored pass, page cache dropped / warm | 3.4-3.5 s / 3.2 s (bound by the kernel, not this disk) |
| top 10 eigenvalues of i(C - C^T) from the bits, page cache dropped | 55 s |
| points pass, C - C^T / C alone | 24.8 s / 20.9 s |

Top 10 eigenvalues, end to end: from the bits **32 + 55 = 87 s**. From the points, ~16 passes of
~25 s = **~400 s** (passes measured, their count taken from the bits' run). The bits win by
~4.5x. Break-even is at about 32 / (24.8 - 3.3) = **1.5 passes**. A relation count (one pass of
C) is still faster from the points: ~21 s against 32 s for the sprinkle alone.

### 2.3 The maintainer's machine, n = 10^6 in 4D (BENCHMARKS.md, R2.md §3; not re-run)

i9-10850K, 10 cores, NVMe at ~2.5-3 GB/s with thermal throttling. The bits are 62.5 GB: sprinkle
198-242 s, a pass 15-27 s, top 10 eigenvalues 344 s with the block solver. Scaling §2.2's pass
(n^2, and 10 cores against 4) gives a pass from the points of **~110 s, against 15-27 s**. The
top 10 would take ~16 x 110 s = ~30 min against 242 + 344 s = ~10 min from the bits, but with
32 MB on disk instead of 62.5 GB. A relation count would take ~90 s from the points against
242 + 22 s.

At **n = 10^7** the bits are 6.25 TB and cannot be stored. From the points a pass is ~3 h on
that CPU and the top 10 about two days. A GPU at the 50-100x of R2.md §3 (an estimate, not
measured) would bring a pass to ~2-4 min.

### 2.4 Other spacetimes: the cost of one pair test

Single thread, ns per pair, 4,000 random points (a throwaway C++ benchmark; its listing is in
§5):

| spacetime | relation test | ns / pair | vs Minkowski 4D |
|---|---|---|---|
| Minkowski 3D | closed form | 0.74 | 0.85x |
| Minkowski 4D | closed form | 0.87 | 1x |
| de Sitter 4D (global, embedded as the hyperboloid) | the 5D chord timelike and future-directed | 1.05 | 1.2x |
| flat 4D, periodic space (3-torus) | shortest image per coordinate | 0.96 | 1.1x |
| conformally flat (FLRW, de Sitter's conformal patch) | Minkowski's test after one O(n) map of the points | 0.87 | 1x |
| Schwarzschild 4D (proxy: shooting on the impact parameter, 64-point quadrature x 30 bisections) | null geodesics, numerical | 13,000 | 15,000x |
| the same, 200 points x 40 bisections | | 56,000 | 64,000x |

The Schwarzschild proxy follows the method of He and Rideout, who sprinkled into Schwarzschild
and decided each relation by shooting null geodesics, integrated with Simpson's rule on 512
subintervals, after closed-form bounds that settle the easy pairs first
([arXiv:0811.4235](https://arxiv.org/pdf/0811.4235)). Those bounds would cut the average, but a
pass at n = 10^5 that still needed numerics for 1% of its pairs would take ~10 min on one core
against 0.3 s from the bits. For such spacetimes the relations are computed once and stored.

The larger causal-set codes take the same split. Cunningham and Krioukov's generator samples
conformally flat (FLRW-type) spacetimes, tests the pairs once (on a GPU) and keeps the relations
as a dense bit matrix or sparse lists for the measurements that follow
([arXiv:1709.03013](https://arxiv.org/abs/1709.03013)).

## 3. Why: the cost model

Per pass over the order, for the pairs i < j (n^2 / 2 of them):
- **from the bits:** read n^2 / 16 bytes, then the kernel's work per relation. In RAM this is
  ~15 G pairs/s on 4 cores. Out of core it is the disk's rate, 8 pairs a byte: ~25 G pairs/s
  at 3 GB/s.
- **from the points:** test every pair (Minkowski: ~1 G pairs/s a core in the sprinkler's
  kernel; ~0.5 G a core with the bit visits of a pass), then the same kernel work. A CPU with c
  cores beats a disk of B GB/s only when c x 0.5 G > 8 B G, which means about 50 cores for one
  NVMe drive. Below that the bits are faster per pass. A GPU tests ~50-100x
  faster than a CPU and crosses that line.
- **making the bits** costs one pass of tests plus writing n^2 / 16 bytes. The points pay
  nothing up front, so they win every workload of fewer passes than (sprinkle time) / (points
  pass - stored pass): about 1.5 in 4D at n = 300,000. They also win below n ~ 30,000, where the
  stored pass's fixed costs dominate.
- **2D is different in kind:** the sweep is O(n log n), not O(n^2), so the points win at every
  size.
- **the pair test's cost multiplies the points' side only.** A closed-form test (1-1.2x
  Minkowski) changes nothing above. A numerical one (10^4-10^5x) leaves only the bits.

## 4. Recommendation for R2

1. **A sprinkled set always stores its points** (n x d float64, plus the spacetime and the
   seed). Saving writes the points, and loading reads them. This is the canonical data, and it
   is all that ever goes to disk unless the user asks for the bits.
2. **`c.C` is computed from the points by default** (the maintainer's lean). Products, rows,
   single relations, relation counts and other one-pass work run on the points.
3. **The bits are a derived value** (the derived-value cache, so the project rule holds). They
   are built automatically when an operation is known to need many passes or random access to
   all relations (the top-k eigensolvers in 3D+, links, interval counts) and the bits fit on
   the disk. A one-line note says so, with the size and the time it takes. The user can force
   either way (`c.materialize()` / a setting).
4. **2D, and any spacetime with global null coordinates:** never build the bits for products.
5. **Spacetimes without a closed-form test** declare it. Their sprinkle computes the bits at once
   and keeps the points as well.
6. **Next measurements:** re-run §2.3 on the maintainer's machine. Decide on a GPU (R2.md §5),
   which is what would make the points win in 4D outright.

## 5. Caveats

- Measured on a 4-core VM; the maintainer's 10-core machine has a slower disk relative to its
  cores, which narrows the gap (§2.3 scales the VM's test rate, it is not a measurement).
- The eigensolver's pass count from the points is taken from its run on the bits (the same
  operator, so the same iteration); the end-to-end time from the points is passes x pass time.
- The Schwarzschild figure is a proxy of the method's cost, not a validated causality test.
- GPU figures are R2.md's estimates; nothing was run on a GPU.
- The pair-test benchmark (C++, `g++ -O3 -mavx2 -ffp-contract=off`, one thread): Minkowski as
  `MinkowskiDiamond::causal_row` (dt > 0 and dt^2 > |dx|^2 over coordinate-major arrays); de
  Sitter the same test on the 5 embedding coordinates; periodic with `e -= L * nearbyint(e / L)`
  per spatial coordinate; Schwarzschild as described in §2.4 (radial range 2M < r, no turning
  points).
