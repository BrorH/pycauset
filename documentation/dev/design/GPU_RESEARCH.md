# GPU acceleration for PyCauset: viability research

Research record, 2026-12-15 (R2 §0: GPU research only; any implementation is R3). Written for the maintainer at the top and for implementers further down.

## The short answer

A GPU is worth adding to PyCauset, but as a narrow tool for three kinds of work, not as a second engine. Those three are:

- **Counting** (interval abundances, the Benincasa-Dowker action, `C @ C`): tens to hundreds of times faster.
- **Large dense spectra** (Sorkin-Johnston vacuum, entanglement entropy): sizes no desktop reaches today.
- **4D causal sets of 10^6 to 10^7 elements**, computed straight from their points without ever storing the matrix.

For most of what people run today, at n up to about 10^5, the CPU engine already answers in seconds. There a GPU only turns seconds into fractions of a second.

This report reads easiest at the top and gets more technical towards the end. The last sections are written for whoever builds it.

## Three facts that decide it

1. **Gaming GPUs are slow at float64.** A consumer card does float64 at 1/64 of its float32 speed, about what a good desktop CPU does. GPUs win big on integers and bits, and on expensive data-centre cards. PyCauset's order layer already computes in integers and bits, which is lucky.
2. **A GPU cannot read a disk faster than the CPU can.** A causal matrix stored on disk (R1's headline: n = 10^6, 62.5 GB) stays limited by the disk. At that size the GPU's route is to skip the file and rebuild the relation from the points on the card, every pass.
3. **PyCauset's exact arithmetic makes GPU answers identical to CPU answers** for counts, links, chains and causal-matrix products, bit for bit. That is rare, and it lets a GPU route follow the project's rules. Dense eigensolvers on a GPU would not match the CPU bit for bit, so they need a decision.

## Recommendation

- **Build it in R3**, CUDA only, as an optional plugin (`pip install pycauset[cuda]`). It covers the order layer's exact operations plus one opt-in path for dense spectra. Do not port the matrix engine's element-wise, dtype and view machinery: those operations wait on memory, not arithmetic, so a GPU cannot speed them up.
- **Decide with a two-week test first.** Three small benchmarks on a modern NVIDIA card (listed at the end) confirm or kill the big estimates. Your GTX 1060 can check that results are correct, using CUDA 12, but it cannot give the performance verdict. Renting a modern card by the hour for a day or two can.
- **Finish three R2 CPU items first.** They are needed either way and they change how much a GPU adds: the real skew-symmetric spectrum solver, 4D links from coordinates, and a true block kernel for `C @ X`.

**Nothing changes for anyone without an NVIDIA card**, including every Mac: the CPU engine stays the complete product, and the GPU plugin only adds speed where it is installed.

**The ongoing cost is real.** A second compiler toolchain; CI that can build GPU code on every pull request but test it only nightly or by hand; seven GPU architectures per build; a new CUDA major version every year or two (CUDA 12 to 13 already happened), at roughly an agent-week each; and every exactness test run twice, once per route.

## What gets faster and what does not

Today's times are measured or extrapolated on CPUs (a 4-core cloud machine and the 10-core Windows PC). GPU figures are estimates from published hardware rates; no PyCauset code has ever run on a GPU.

| Work | Today on a CPU | With a GPU (estimate) | Verdict |
| --- | --- | --- | --- |
| Interval counts, BD action, `C @ C`, n = 10^5 | 5 min (4D) to 20 min (2D) | seconds | Big win, exact |
| Full Pauli-Jordan or SJ spectrum with vectors, n = 2×10^4 | 1 to 2 h | about 3x on a gaming card, 30 to 100x on a data-centre card | Big win, values differ in the last digits |
| Full spectrum, n = 5×10^4 | does not fit in 32 GB of RAM | minutes on an 80 GB card, but only as a real skew-symmetric problem; complex needs 120 GB or more | New sizes become possible |
| 4D products straight from points, n = 10^6 | 2 to 3.5 min per pass (extrapolated) | under a second per pass | Big win; makes n = 10^7 practical |
| 4D links, n = 10^6 | hours to days | depends on a from-points algorithm still to be designed | Research first |
| Top-k Pauli-Jordan eigenvalues, n ≤ 10^5 | 1 to 10 s | under 1 s | Small win |
| Anything read from disk each pass (n = 10^6 stored bits) | about 19 s per pass | about the same | No help |
| 2D sweeps, longest chain, layers | milliseconds to seconds | not faster | No help |
| Element-wise maths, dtype and view operations | limited by memory speed | slower when the data must travel to the card | No help |
| Small problems (n below about 5,000) | milliseconds | starting the GPU alone takes 0.2 to 0.5 s | No help |

A *pass* is one multiplication of the matrix by a block of vectors; finding the top eigenvalues ("top-k") takes 10 to 40 passes. A *data-centre card* is an A100, H100 or B200 class GPU, usually found on university clusters.

**One more case: spectra in single precision.** Gaming cards are fast at float32. A complex64 Pauli-Jordan spectrum, which PyCauset already offers, would likely run 10 to 30 times faster on one (estimate). Whether single precision is accurate enough is a physics question.

## The typical workflow

The R1 workflow (sprinkle, count relations, links, longest chain, Pauli-Jordan top-k) at n ≤ 10^5 barely changes: it already takes seconds. The research workflows that groups say they cannot finish do change:

- entanglement entropy and SJ spectra stuck at n ≈ 4×10^4;
- interval-abundance actions that take "several days on a cluster" at n = 2×10^4;
- 4D sets that need 10^6 elements or more.

Those are the users a GPU route is for.

## What causal-set researchers actually compute

Matrix sizes in the field are modest, but ensembles are large. Dense linear algebra runs at n ≈ 10^3 to 4×10^4. Relation-only work goes to 10^6, rarely 10^8. Most papers average over 5 to 100,000 sprinklings. Much of the slowness that papers report comes from software (Mathematica, pure Python, naive loops), which a good CPU library already fixes by 10 to 1000 times. A GPU is a further step on top of that.

| Research line | Main computation | Sizes in recent papers | What limits it | GPU fit |
| --- | --- | --- | --- | --- |
| Sorkin-Johnston vacuum, Pauli-Jordan spectrum | triangular solve and full Hermitian eigendecomposition, float64 | 2×10^3 to 3.6×10^4, often a single realisation | O(n^3) time, 16n^2 bytes of memory | Strong; float64 hardware needed at large n |
| Entanglement entropy (Sorkin's formula) | two full eigendecompositions and a generalized eigenproblem | 1.5×10^4 to 4×10^4, 5 to 10 realisations; 4D would need 10^5+ | same | The strongest single target |
| Benincasa-Dowker action, d'Alembertian, interval spectra | masked `C @ C` and a histogram, integers | 10^4 to 2×10^4 ("several days on a cluster"); up to 10^5 sprinklings | algorithm and memory | Excellent, exact |
| Dimension estimators, chains | popcounts, sums of `C^k`, longest chain | 10^3 to 2.5×10^4 | not limiting | Good for `C^k`, otherwise not needed |
| Spectral dimension (random walks) | sparse products on the link graph | 10^8 in 2D, 4×10^5 in 4D | memory ("64 and 6400 GB") | Moderate |
| Curved spacetimes | relations from coordinates, sometimes geodesics per pair | 10^6 (4 TB of RAM without bit packing) | storage | Bit packing does most of it; GPU for the pair tests |
| Monte Carlo of 2D orders | action updates on tiny sets, millions of steps | n = 50 to 300, one study used 284 core-years | number of steps | A different product; not this backend |
| Machine learning on causal sets | graph neural networks in PyTorch | 10^4 sets of n = 2048 per class | generating the sets | Fast batched generation, handed over by DLPack |

**Prior art.** Only one causal-set code has used a GPU: Will Cunningham's CausalSet (CUDA on Tesla K40/K80, 2015 to 2018). It used the GPU only to build the relation from coordinates. Its action computation ran on the CPU with AVX2 bitsets and popcount, the same design as PyCauset's bit kernels. No group has since moved counting or spectra to a GPU. A GPU PyCauset would be the first.

## Workload by workload

CPU numbers are measured unless marked "extrapolated". "VM" is a 4-core cloud machine (Granite Rapids, AVX-512, measured for this report, 2026-12-15). "PC" is the maintainer's 10-core i9-10850K with 32 GB and an NVMe drive (R1 records). GPU columns are estimates.

| Workload | CPU today | GPU route and estimate | Gain | Confidence |
| --- | --- | --- | --- | --- |
| Sprinkle 4D and write the bits | VM 4.7 G pair tests/s (n = 5×10^4: 0.26 s); PC n = 10^6: 200 to 250 s, writing 62.5 GB | pair tests are 50 to 100x faster, but the bits must still go back to RAM or disk | small unless the bits stay on the card | high |
| Relation count, row sums, chains from stored bits | VM: milliseconds; PC n = 10^6 out of core: 15 to 25 s per pass, disk-bound | none from disk; trivial if resident in GPU memory | none on disk | high |
| Closure product (C − C^T)X, stored bits in RAM | VM n = 10^5, w = 16: 0.96 s (167 G pair-vector terms/s); compute-bound, bits read at 0.65 GB/s | bits resident in GPU memory (n ≤ 6×10^5 on 24 GB): 0.01 to 0.1 s | about 200x at peak; 10 to 50x expected in practice | medium |
| Products straight from 4D points | VM n = 10^5, w = 16: 2.1 s; 2.4 G pair tests/s at w = 16 (single-vector products reach about 4 G/s) | float32 filter plus integer tensor cores: about 3×10^12 pair tests/s on an RTX 4090; n = 10^6: about 0.4 s at peak, 0.5 to 1 s in practice; n = 10^7: 40 to 100 s per pass | 50 to 200x; only 5 to 10x if done in plain float64 on a gaming card | medium-low |
| 2D products and chains by dominance sweep | VM n = 10^5 closure, w = 16: 0.16 s; PC n = 10^6 top-10: 23 s | a GPU merge-based sweep pays only past n ≈ 10^8 | none | medium-high |
| `C @ C`, interval abundances | VM: 2D n = 2×10^4 abundances 8.5 s; `C @ C` at 0.3 T bit operations/s in 2D, 2 to 2.6 T in 4D; grows as n^3 | int8 tensor cores: about 330 T exact multiply-adds/s peak on an RTX 4090, 1000 T on an H100 | 50 to 300x | medium |
| Links (transitive reduction) | VM 4D n = 2×10^4: 0.13 s; PC n = 10^5: 4.9 s; VM n = 10^5: 5.5 s; extrapolated about 1 h at 10^6 in RAM, hours to days out of core | bits in GPU memory with early exit (n ≤ 6×10^5); beyond that a from-points witness search | 10 to 50x in memory; research beyond | low-medium |
| Top-k Pauli-Jordan in 4D (link lists) | VM n = 5×10^4: links 1.0 s plus solve 1.2 s, half of it products | sparse products 10 to 20x; small dense steps stay on the CPU | 2 to 5x for the whole call | medium |
| Top-k out of core, n = 10^6 stored | PC: 344 s, 15 passes at 19 s each | disk-bound either way | 0 to 30% | high |
| Dense `eigh` / `eigvalsh` / `eig` | VM: complex `eigvalsh` n = 4096 10.3 s, `eigh(iD)` 63 s; PC: complex `eigvalsh` n = 10^4 about 2.5 min | gaming card: memory-bandwidth-bound reduction, complex n capped near 2.2×10^4 by memory; H100: real `eigh` n = 5×10^4 in 80 s (measured, published) | about 3x gaming (up to 5x), 30 to 100x data-centre at n ≥ 2×10^4 | medium |
| Dense GEMM, LU, solve in float64 | VM 130 to 160 GFLOP/s; PC about 0.5 TFLOP/s | gaming card native float64 ≈ the CPU; emulated float64 7 to 13 TFLOP/s on RTX 4090/5090; H100 about 60 | ≤ 2x gaming native; 10 to 50x data-centre | high |
| Element-wise maths, casts, comparisons | memory-bound | the trip over PCIe (25 GB/s) is slower than reading host RAM | none | high |

## Fact 1 in detail: float64 is a data-centre feature

On gaming and workstation cards, float64 runs at 1/64 of float32. That is roughly a desktop CPU's speed, and on laptops it is slower than the CPU. Integer and int8 tensor-core throughput, by contrast, is hundreds of times higher. Peak vendor figures, late 2026:

| Device | float64 TFLOP/s | float32 TFLOP/s | int8 tensor TOPS (dense) | Memory | Bandwidth |
| --- | --- | --- | --- | --- | --- |
| 10-core desktop CPU (i9-10850K class) | about 0.5 to 0.7 | about 1.2 | none | 32 to 128 GB RAM | 40 to 90 GB/s |
| Laptop RTX 50 series | about 0.2 to 0.5 | 12 to 32 | not checked | 8 to 24 GB | 0.4 to 0.9 TB/s |
| RTX 4090 | 1.3 | 83 | 660 | 24 GB | 1.0 TB/s |
| RTX 5090 | 1.6 | 105 | 838 | 32 GB | 1.8 TB/s |
| RTX PRO 6000 Blackwell | about 2 | 125 | about 1,000 | 96 GB | 1.8 TB/s |
| A100 | 9.7 (19.5 on tensor cores) | 19.5 | 624 | 40 or 80 GB | 1.6 to 2.0 TB/s |
| H100 | 34 (67 on tensor cores) | 67 | 1,979 | 80 GB | 3.35 TB/s |
| B200 | 37 | about 75 | 4,500 | about 180 GB | 8 TB/s |
| B300 (Blackwell Ultra) | 1.2 | 75 | about 150 | 288 GB | 8 TB/s |
| AMD MI300X | 82 (163 on matrix cores) | 163 | about 2,600 | 192 GB | 5.3 TB/s |

- **B300 cut both float64 and int8.** It is a poor target for this work. NVIDIA's next generation (Rubin) restores 33 TFLOP/s of native float64.
- **Float64 emulation** (the Ozaki scheme, in cuBLAS since CUDA 13.0 Update 2) computes float64 matrix products on int8 tensor cores. It reaches 7 to 10 TFLOP/s on an RTX 4090 and about 37 on an RTX PRO 6000. Two cautions: its automatic mode picks the precision by a heuristic, which PyCauset's rules forbid unless it is pinned explicitly. And factorizations built on fixed-precision emulated products have lost accuracy badly in published tests (a 7×10^-2 error in an inverse against 2×10^-15 native).
- **Apple GPUs have no float64 at all.** Intel Arc cards do float64 at about 1/16 rate.

The consequence: on gaming cards, every fast kernel must work in integers, bits, or float32 only where we can prove it gives the same answer. Float64-heavy work (dense spectra) is a data-centre story, with one exception covered in the eigensolver section.

## Fact 2 in detail: where the data lives

| Path | Bandwidth |
| --- | --- |
| NVMe drive (PC, measured) | 3.4 GB/s, dropping to 0.6 to 0.9 GB/s after minutes of heat |
| Thunderbolt eGPU | about 3 to 6 GB/s |
| Laptop GPU link (PCIe x8) | about 12 GB/s |
| PCIe 4.0 x16, pinned memory | about 25 GB/s (ordinary memory: 6 to 15 GB/s, worst on Windows hybrid-core CPUs) |
| PCIe 5.0 x16, pinned memory | about 50 GB/s |
| Desktop RAM | 40 to 90 GB/s |
| Grace Hopper CPU-to-GPU link | a few hundred GB/s |
| Gaming GPU memory | 1,000 to 1,800 GB/s |
| Data-centre GPU memory (HBM) | 3,000 to 8,000 GB/s |

- **Fits in GPU memory:** upload once, run every pass on the card. This is where the big gains are.
- **Larger than GPU memory but in RAM:** stream it through a few pinned buffers. That works at 25 to 50 GB/s, roughly RAM speed.
- **Larger than RAM, on disk:** every pass is limited by the disk, whatever the processor. GPUDirect Storage (Linux only), DirectStorage (Windows, built for games) and unified memory do not make a drive faster.
- **Unified memory cannot hold more than the card on Windows.** On Linux it can, but a pass that sweeps the whole matrix evicts every page before reuse. Explicit streaming is always at least as good.

## Fact 3 in detail: exact arithmetic travels

The order layer computes in three domains: bits, exact integer counts, and float values put on int64 "digit lanes" (`ExactSum.hpp`). Integer addition gives the same result in any order. So a GPU that sums the same integers in a different order, on thousands of threads, returns exactly the CPU's bits. (The eigensolver's products first round each input to one digit, about 13 significant figures; a GPU applies the same rounding, so the bits still match.) ORDER\_LAYER.md already anticipated this ("one products kernel for … a GPU, with identical answers").

The integer domains also map onto the GPU's fastest units. An int8 tensor core multiplies 0/1 relation tiles by bytes of the digit lanes and accumulates in int32. That stays exact for up to 2^31 / 255 ≈ 8.4 million terms, a whole row at n = 10^6, before a carry is needed. So the project's exactness design, chosen for reproducibility, happens to be the design that lets gaming GPUs go fast.

Dense LAPACK-style work is different. cuSOLVER gives the same bits run to run on the same card and library version, but never the same bits as OpenBLAS, nor across different GPU models.

## How it fits what PyCauset already has

It fits well, because the R2 layers already separate *what is asked* from *how it is computed*. A GPU becomes one more route under the order layer and one more implementation behind the block product. The dtype × class × view system does not change.

### Where it plugs in

1. **The order layer's families** (`include/pycauset/order/Families.hpp`, `src/order/families/`): products, counts, intervals, reduction (links), ranks, materialise. They never see a dtype and compute in three domains, so a GPU version is about six to eight kernels, not hundreds. Each is another route with the same answer (invariant 3 of Order Layer.md), so the planner may choose it by cost, exactly as it chooses between points and bits today. On the producer side, two additions: points whose row test runs on the card, and stored bits kept resident in GPU memory.
2. **`matrix_block_multiply`** (`include/pycauset/math/LinearAlgebra.hpp:112`), the only product the block Krylov-Schur solver calls. A GPU closure, points or link-list product behind it speeds up every top-k path without touching the solver. The solver's small dense steps (orthogonalisation in Eigen, about 1 GB of basis at n = 10^6) can stay on the CPU at first.
3. **Dense spectra** as a separate, explicit entry: cuSOLVER's `Xsyevd` / `heevd`, and a real skew-symmetric route once the CPU one exists. Never chosen automatically.
4. **Not ported:** the operator layer's map / zip / reduce families, the value reader (`src/math/Values.hpp`), the 15 dtypes and the views. That work is memory-bound and serves NumPy parity, not the workloads (OPERATOR\_LAYER.md §1, "What the workloads touch"). Copying data to a card and back would make it slower.

### Keeping the project's rules

- **No silent fallbacks.** If the GPU route is requested and fails, the call raises. The old `AutoSolver` caught every GPU error, printed it and quietly ran the CPU; that is one reason it was removed.
- **The planner may pick the GPU only where the answer cannot change.** That holds for the exact families. Dense float routes (cuSOLVER, cuBLAS) give different last digits, so they are opt-in by the user and never a planner choice.
- **Guesses never decide a value.** cuBLAS's automatic float64 emulation chooses its precision by inspecting the data. If emulation is used at all, its mode and bit count must be pinned.
- **One kernel per family, not per dtype.** The GPU kernels are templated on block width and tile form, the same way the CPU families are.
- **No caching outside the derived-value cache.** A copy of the bits in GPU memory is a *residency* of a value, like the pending storage of a points-backed set. It needs a short design note: where it is held, how it is keyed to the storage version, and when it is freed.
- **Results independent of the machine.** True for the integer families. The pair test needs care (see "Exactness"). Dense results are not machine-independent, so they need a documented tolerance.
- **One module.** A plugin must not carry its own copy of the core's process-wide state (thread pool, memory governor, Ctrl-C). The core should hand the plugin a small table of C functions instead.
- **Ctrl-C and progress.** GPU work is launched tile by tile, so `core::LoopProgress` keeps working. Short kernels are needed anyway: Windows kills a kernel that holds a display GPU for 2 seconds.
- **Memory pacing.** The memory governor gains a GPU-memory budget, with the same announce-or-refuse rules as RAM.

### What the user would see

- **Start with an explicit switch**, in the style of `pc.set_order_route`: for example `pc.set_device("cuda")`, with the kernel log showing `order.route: gpu`. Once the routes are proven equal in CI, the planner can use the GPU by itself for exact families, announcing it.
- **Dense spectra stay explicit**, for example `pc.eigh(iD, device="cuda")`, with the tolerance documented.
- **DLPack** for dense results and vectors, so CuPy and PyTorch receive them without a copy. Bit-packed matrices have no DLPack layout and stay inside PyCauset.
- This answers OPERATOR\_LAYER.md §7, decision 3: a GPU does not need a Python-visible `LinearOperator`. The engine-only operator is enough.

### Lessons from the parked CUDA code

`experimental/cuda` (about 6,000 lines) is a record, not a starting point. A fresh read confirms the maintainer's 2026-12-11 decision to start from scratch:

- It accelerated dense float GEMM and factorizations, which are not the causal-set hot paths. The bit closure product and the pair test were never ported.
- Its Arnoldi driver re-uploaded the whole dense matrix on every step, which erased any gain.
- Every GPU call fell back to the CPU silently, and a cost-model router could change which code computed a float result.
- It was never measured: no GPU number exists anywhere in the repository's history.
- The maintainer's GPU is a GTX 1060 (Pascal). CUDA 13 dropped Pascal, so that card cannot run a CUDA 13 backend. A CUDA 12.9 build still targets it; see "Your card: a GTX 1060".

## Kernel by kernel

From here the report is technical. Rates for the RTX 4090 are used as the gaming-card reference (82.6 TFLOP/s float32, 41 T integer instructions/s, 0.65 T float64 instructions/s, 660 TOPS int8 tensor) and the H100 as the data-centre one. Every GPU figure is arithmetic on published rates, not a measurement.

### Products from points: C X and (C ± C^T) X

**Today.** A pass tests n^2/2 pairs. The VM measured 2.4 to 4 G pair tests/s on 4 cores (closure from 4D points, n = 10^5, w = 16: 2.1 s). At n = 10^6 that is 5×10^11 pairs, so about 2 to 3.5 minutes per pass on today's CPUs. R2.md §3 estimated 20 to 50 s; the measured rate suggests more.

**GPU design, in two halves:**

1. *The predicate.* Thread blocks hold tiles of i and j points in shared memory. Each pair is first tested in float32 with a proven error bound: s = dt^2 − |dx|^2, decided when |s| > c·ε\_32·(dt^2 + |dx|^2). The bound must cover the float64-to-float32 conversion and every pair whose float64 answer could flip. Pairs inside the band (measured: 6×10^-7 to 1.3×10^-6 of them) are re-tested with the CPU's exact float64 expression, compiled without fused multiply-add (`-fmad=false`). About 15 float32 instructions a pair gives about 2.75×10^12 pairs/s on an RTX 4090. Results are packed into bits with `__ballot_sync`.
2. *The sums.* Each column's int64 digit is split into 8 bytes; the 0/1 tile times the byte columns runs on int8 tensor cores with int32 accumulation, which is exact for a whole row at n = 10^6. The bytes are recombined once per output (O(n·w) work). Closure products use the same tile and its transpose.

**Estimate at n = 10^6, w = 16:** 5×10^11 pairs × 128 byte columns × 2 directions ≈ 1.3×10^14 multiply-adds, about 0.4 s at the 4090's peak, overlapped with 0.18 s of predicates. So **about 0.4 s a pass at peak, 0.5 to 1 s in practice, against 2 to 3.5 minutes**. At n = 10^7 it is about 100 times more: 40 to 100 s a pass, and a top-10 solve in 10 to 25 minutes, against hours per pass on a CPU.

**Without the float32 filter**, a gaming card doing the float64 test natively manages about 5×10^10 pairs/s: about 10 s a pass at 10^6, still 10 to 20 times the CPU. An H100 does the float64 test natively at about 1.4×10^12 pairs/s (0.36 s a pass) with no filter at all.

**Caveat for physics.** In 4D, the Pauli-Jordan operator and the propagators use the *link* matrix, not C. So 4D products of C from points serve counts, row sums, `C @ x` and C-based operators. The 4D Pauli-Jordan workflow needs links from coordinates first (below).

### Closure product from stored bits

**Today.** Compute-bound, not memory-bound: on the VM, (C − C^T)X at n = 10^5, w = 16 reads the bits at only 0.65 GB/s while doing 167 G pair-vector terms/s. Each set bit costs 2w int64 additions (a gather and a scatter).

**GPU.** Keep the bits resident and use the same tile-times-bytes tensor-core product. At n = 3×10^5 (5.6 GB of bits), w = 16: about 1.2×10^13 multiply-adds, roughly 0.04 s, plus 6 ms to read the bits from GPU memory. The VM takes about 8.6 s. Scatter conflicts disappear because each tile writes its own partial sums, combined in integers.

**How much fits.** The stored triangle takes n^2/16 bytes: n ≈ 3.5×10^5 on 8 GB, 6×10^5 on 24 GB, 7×10^5 on 32 GB, 1.1×10^6 on 80 GB (so n = 10^6 fits on an H100), 1.7×10^6 on a B200. Workspace and the Krylov basis take some of that.

### Counting: `C @ C`, interval abundances, Benincasa-Dowker layers

**Work.** For each related pair (i, j), count the elements between them: popcount(future(i) AND past(j)). About n^3/6 bit operations for a dense order. The n^2 counts themselves are never needed: the histogram of abundances and the link flags can be reduced inside the kernel, so nothing of size n^2 is written. R1 learned this the hard way: `C @ C` at n = 2×10^5 spent its 769 s writing a 76.8 GB result.

**GPU options, by rate on bit-AND-counts per second:**

| Route | RTX 4090 | H100 | Notes |
| --- | --- | --- | --- |
| popcount on ordinary cores | about 1.6×10^14 | about 1.3×10^14 | simplest; rate per SM is a recollection, to be measured |
| int8 tensor cores (0/1 expanded in shared memory) | about 3.3×10^14 | about 1×10^15 | portable across NVIDIA generations except B300 |
| 1-bit tensor cores (AND + popcount) | about 2.5×10^15 (spec-sheet extrapolation) | about 5×10^15 (measured on GH200) | missing from Blackwell's new tensor instructions and from AMD; an optional fast path only |

**Today against GPU.** The VM does 0.3 T bit operations/s in 2D and 2 to 2.6 T in 4D, where it skips empty words. At n = 10^5 that is about 15 to 20 minutes in 2D and 5 in 4D (the measured n = 2×10^4 abundance run scaled as n^3; the raw C @ C rate alone would give 9 and 1 minutes). The 4090's tensor-core route needs about 1.7×10^14 operations: 0.5 s at peak, a few seconds in practice. At n = 10^6: about 8 minutes on a 4090, 3 on an H100, against roughly ten days on the VM in 2D and one to four in 4D. Tensor cores do not skip zeros, and in natural (time) order almost no tile is empty: measured, only 3 to 6% of 128- or 256-wide tiles in 4D are empty and under 1% full, and none in 2D are empty. The CPU's word-level skipping is worth about 7x in 4D; the GPU gives that up, and the ratios here already use the CPU's faster 4D rate.

**Beyond GPU memory.** Hold a panel of rows (65,536 rows of n = 10^6 bits is 8.2 GB) and stream column panels. That moves about 0.9 TB over the whole run: 36 s at PCIe 4.0, less than the compute time.

### Links (transitive reduction)

**Today.** The CPU walks each element's future in label order and ORs in the futures of links found so far. VM: 0.13 s at n = 2×10^4 in 4D. PC: 4.9 s at 10^5. Measured to n = 10^5 (5.5 s on the VM), it grows as n^2.3 and steepens towards n^2.9, so about an hour at 10^6 if the bits fit in RAM. Out of core it reads rows in random order, which is where "hours to days" comes from.

**GPU.** Rows are independent, so all n walks run in parallel when the bits are in GPU memory (n ≤ 6×10^5 on 24 GB). Alternatively, a masked boolean product can stop a tile as soon as every related pair in it has a witness. Estimate 10 to 50x; low confidence, because the work per row is uneven.

**From points (the R2 research item).** For each related pair, look for a witness point inside its interval in a spatial grid, with the exact pair test. Any hit proves the pair is not a link; only unresolved pairs get a full exact scan. The guess only orders the work, every decision is an exact test, so it keeps the rules. FIELDS\_ON\_RELATIONS.md's cell-witness idea (a boolean product on cells, then exact tests on candidates) has the same shape and is just as GPU-friendly. Recommendation: design the CPU algorithm in tiles from the start, so the GPU version is a port, not a rewrite.

**Size.** 4D links per element grow with n: 49 at 5×10^3, 108 at 2×10^4, 178 at 5×10^4 and 257 at 10^5 (measured; about n^0.53), so about 900 at 10^6 and 3,000 at 10^7. So n = 10^6 has about 9×10^8 links: 3.5 GB of uint32 columns, which fits on a card. At 10^7 it is about 3×10^10 links, 120 GB: past any single card, so 4D Pauli-Jordan at 10^7 needs several GPUs or links regenerated from points on the fly. A product over the link lists then takes about 0.3 s a pass on a 4090 (about 256 GB of scattered reads; the vectors do not fit in its cache).

### Chains, layers and ranks

Points sorted by time are already in topological order. rank(j) = 1 + the maximum rank of the elements before j. A GPU takes blocks of about 4,096 columns in order and reduces each block's maximum over all earlier points in parallel; maxima are exact. One pass of pair tests: about 0.3 s at 10^6 on a 4090. The CPU from 4D points takes 0.47 s at 5×10^4, so about 3 minutes at 10^6. A large ratio, but chains are rarely the bottleneck. Low priority.

### 2D sweeps

The 2D light-cone shortcut (sort plus a Fenwick tree) is O(n log n) and already takes milliseconds at 10^6. A GPU version exists in principle (merge-based dominance counting on CUB primitives) but pays only beyond n ≈ 10^8. Keep it on the CPU.

### Sprinkling and writing the bits

The pair tests are 50 to 100 times faster on a card, but a sprinkle at 10^6 writes 62.5 GB to disk, and that takes 200 s whatever computes the bits. A GPU sprinkle only pays when the bits are used on the card. With points-backed sets (R2's coordinate causal set) the bits are usually not written at all.

## Beyond GPU memory: the out-of-core arithmetic

A pass of the closure product over stored bits does 2w integer additions per stored bit, and a bit is 1/8 of a byte. So its arithmetic intensity is 16w additions per byte read: 64 at w = 4, 256 at w = 16. Only the bits stream; the vectors (n·w·8 bytes, 64 MB at n = 10^6 and w = 8) stay put.

n = 10^6, 62.5 GB of bits, one 4-to-8-wide pass:

| Where the bits are, what computes | Per pass | Limit |
| --- | --- | --- |
| PC today, bits on NVMe | 19 s (measured) | disk |
| CPU, bits in RAM (needs a 128 GB machine) | about 9 s (the PC's kernel at 7 GB/s of bits, w = 1 to 4) | CPU arithmetic |
| Gaming GPU, bits in RAM, plain float64 sums | about 8 s | float64 rate |
| Gaming GPU, bits in RAM, integer tensor-core sums, PCIe 4.0 / 5.0 | about 2.5 s / 1.25 s | PCIe |
| Any GPU, bits on NVMe | 19 s | disk |
| H100 80 GB, bits resident | under 0.1 s | GPU memory |
| Grace Hopper or MI300A (CPU and GPU share fast memory) | about 0.15 s | link |
| Gaming GPU, no bits at all: relation rebuilt from points | 0.4 to 1 s | arithmetic |

- **Bits on disk:** the GPU changes nothing. The R2 CPU items (compressed bit rows, about 2x; explicit reads on Linux; several drives; wider blocks and Chebyshev filtering for fewer passes) help CPU and GPU alike.
- **Bits in RAM, larger than the card:** stream through a ring of 2 to 4 pinned buffers of about 256 MB, never by pinning the 62.5 GB mapping. The CPU copies tiles into a buffer while the card works on the previous one. The hidden cost is about 125 GB of RAM traffic per pass for the copies. On Windows, pinned memory counts against the commit charge.
- **Laptops and eGPUs** (x8, x4 or Thunderbolt links at 3 to 12 GB/s) lose most of the streaming gain. They still win when the data fits on the card or comes from points.
- **The decisive route for n ≥ 10^6 is the points route**, not faster streaming. That is why R2's coordinate causal set matters as much for a GPU as for the CPU.

## Dense linear algebra and eigensolvers

**Libraries.** cuSOLVER has `Xsyevd` (a two-stage version since CUDA 13.4 Update 1), `heevd`, `syevdx`, the nonsymmetric `Xgeev` (a 2026 bug report shows wrong results with repeated zero eigenvalues), `gesvd`, LU, QR and Cholesky. MAGMA mixes CPU and GPU. ELPA has a GPU solver for real skew-symmetric matrices. No production eigensolver works out of GPU memory; past it, the options are several GPUs (cuSOLVERMp, ELPA, SLATE) or the CPU.

**Measured, published.** On an H100, a real float64 `eigh` with vectors at n = 5×10^4 takes 80 s with cuSOLVER (78.5 s of it the tridiagonal reduction) and 73.5 s with MAGMA. A laptop RTX 3000 Ada did four n = 6,000 problems in 7.4 s against 24 s on its CPU.

**Why gaming cards help here despite slow float64.** The tridiagonal reduction, over 90% of the time, is half matrix-vector work limited by memory bandwidth: 1 to 1.8 TB/s on the card against 40 to 90 GB/s for the CPU. The other half is float64 matrix-matrix work that a gaming card does only about 2x faster, so the whole gains about 3x (up to 5x with the two-stage solver) for `eigh` at n ≥ 10^4 on a gaming card, and 30 to 100x on an H100. The VM today: `eigh(iD)` at n = 4,096 takes 63 s, which extrapolates to about 2 hours at 2×10^4 and 16 hours at 4×10^4.

**Memory caps** (about 24n^2 bytes for a real `eigh` with workspace, 48n^2 for complex):

| GPU memory | Largest real n | Largest complex n |
| --- | --- | --- |
| 24 GB | about 31,000 | about 22,000 |
| 32 GB | about 36,000 | about 25,000 |
| 80 GB | about 57,000 | about 40,000 |
| 192 to 288 GB | about 90,000 to 110,000 | about 63,000 to 77,000 |

**Pauli-Jordan spectra should be solved as real skew-symmetric problems.** iA with A real antisymmetric has eigenvalues ±σ. A real skew tridiagonalisation needs a quarter of the arithmetic and half the memory of the complex route PyCauset uses today (a complex copy into `zheevd`). SKEW\_SPECTRA.md already plans it on the CPU (2 to 4x). Doing it first makes the GPU version a port, and moves a 24 GB card's limit from complex n ≈ 22,000 to real n ≈ 31,000.

**The SJ and entanglement pipeline on the card.** Retarded propagator (`trsm`), iΔ, full `eigh`, the positive part W, restriction to a region, the double truncation, the generalized eigenproblem. All dense float64, all available in cuSOLVER and cuBLAS, and all able to stay in GPU memory from the causal matrix to the entropy. This is the single most valuable dense target for researchers, and the most demanding of hardware.

**Ensembles of small problems.** cuSOLVER's batched Jacobi solver only takes n ≤ 32. For n of a few thousand, several streams of ordinary `syevd`. Below about n = 2,000, one LAPACK call per CPU core in separate processes is competitive.

**GEMM, LU and solve.** On a gaming card, native float64 is at most about 2x a desktop, and slower on laptops. Float64 emulation reaches 7 to 13 TFLOP/s on RTX 4090 and 5090 (10 to 20x), with the accuracy cautions above. Data-centre cards give 50 to 80x for large n.

## Which GPU stack

CUDA only, compute capability 7.5 (Turing) and newer, built with nvcc through CMake's CUDA language on MSVC and GCC. Write the kernels so that HIP for AMD could later be a recompile.

| Stack | float64 libraries | Windows | Linux | Verdict |
| --- | --- | --- | --- | --- |
| CUDA 13.x | cuBLAS, cuSOLVER, all mature | yes | yes | **Use.** Runtime libraries are pip wheels on both systems |
| HIP / ROCm 10.x | rocBLAS, rocSOLVER | few consumer cards, Windows 11 only | yes | Later, Linux first, through shared kernel sources |
| SYCL (DPC++, AdaptiveCpp) | via oneMath | Intel only; AdaptiveCpp experimental | yes | No: NVIDIA and AMD targets need a self-built compiler since oneAPI 2025.3 |
| Kokkos 5 | wraps vendor libraries | partial | yes | No: it would replace PyCauset's own thread pool and memory model |
| Vulkan compute | none (float64 optional, often slow) | yes | yes | No linear algebra |
| WebGPU | no float64 | yes | yes | No |
| OpenCL (CLBlast) | BLAS only | yes | yes | Declining; GROMACS dropped it |
| OpenMP offload, nvc++ stdpar, Triton | vendor libraries only | no or community forks | yes | No |

Ginkgo is the closest model: a reference CPU executor that is the test oracle, explicit CUDA and HIP executors that own their memory, and a shared `common/` folder of kernels parameterised only by warp size. About a third of its GPU code is shared. Its authors warn that several backends "can easily exceed the developers' resources". GROMACS, a large funded team, still keeps native CUDA for NVIDIA.

## Packaging and CI

**Recommended: a separate plugin wheel.** The core `pycauset` wheel stays CPU-only and unchanged (about 15 MB). `pip install pycauset[cuda]` pulls `pycauset-cuda13`, which holds only PyCauset's own kernels and depends on NVIDIA's runtime wheels. The core loads it by absolute path from its own folder and fails loudly if the driver is older than 580 or no GPU is present.

| Option | User experience | PyCauset download | Maintenance |
| --- | --- | --- | --- |
| **A. Plugin wheel, NVIDIA libraries as dependencies** | one extra word on Windows and Linux; shares libraries with PyTorch and CuPy | core unchanged; plugin 20 to 80 MB; NVIDIA wheels 0.7 to 1 GB, often already installed | low to moderate |
| B. Plugin with cuBLAS and cuSOLVER bundled | self-contained | 0.5 to 1 GB per file: needs a PyPI limit raise and eats the 10 GB project quota | high |
| C. One wheel with CUDA always inside | zero configuration | core grows; breaks the CPU-only story | not recommended: "use the GPU if found" drifts toward a silent fallback |
| D. Own package index per CUDA version (PyTorch style) | `--index-url` friction | any | high |
| E. Wheel variants (PEP 825 and related) | ideal once installers support them | as A | not in mainline pip or uv as of December 2026; revisit in 2027 to 2028 |

**Facts behind option A.**

- The CUDA 13 wheels dropped the `-cu13` suffix: `nvidia-cublas` (about 400 MB), `nvidia-cusolver` (about 260 MB), `nvidia-cuda-runtime` (3 MB), or the `cuda-toolkit[cublas,cusolver,cudart]==13.*` meta-wheel. JAX, CuPy and RAPIDS ship this way.
- NVIDIA's `cuda-pathfinder` finds these libraries on Linux and Windows.
- PyPI's default limits are 100 MB per file and 10 GB per project, and the repository's `tools/check_pypi_release.py` already guards the quota.
- The CUDA EULA allows redistributing cudart, cuBLAS and cuSOLVER, but depending on NVIDIA's wheels avoids the question.
- Ship compiled code (SASS) for sm\_75, 80, 86, 89, 90, 100 and 120 plus PTX for the newest. A build with PTX only would not run on older drivers. Compile time and size grow with each architecture, so keep the kernels in a few `.cu` units and instantiate only what the families need.

**CI.**

- Every pull request builds the plugin on Linux and Windows without a GPU. The `Jimver/cuda-toolkit` action works; CUDA 13 needs its `crt` headers requested explicitly.
- GPU tests (every GPU route against the CPU engine as the oracle) run nightly or on a label. Two options: a self-hosted runner on the maintainer's machine, gated to labels for safety, or GitHub's hosted Linux T4 runner (paid plans only; check current per-minute pricing) with a spending cap. Windows GPU runs happen locally before a release.

### What a GPU build adds to the download

Today's pycauset 0.8.0 wheel is 16.1 MB on Linux and 11.1 MB on Windows. One release (4 Pythons x 2 systems, plus the source archive) is about 110 MB, so PyPI's 10 GB project limit holds about 90 releases.

NVIDIA's CUDA 13 runtime wheels, at their latest versions:

| Wheel | Linux | Windows | Also pulls in |
| --- | --- | --- | --- |
| nvidia-cuda-runtime | 2.5 MB | 2.8 MB | nothing |
| nvidia-cublas | 401 MB | 383 MB | nvidia-cuda-nvrtc (59 / 50 MB) |
| nvidia-cusolver | 256 MB | 271 MB | cuBLAS, nvidia-cusparse (118 / 127 MB) and nvidia-nvjitlink (47 / 42 MB) |

- **Own kernels plus the CUDA runtime** (the counting and product families) cost about 2.5 MB.
- **Adding cuBLAS** brings the install to about 460 MB.
- **Adding cuSOLVER** for dense spectra brings it to about 880 MB.

Five representative kernels were compiled with nvcc 13.5 to see how compiled code grows:

- Machine code is 32.5 KB per architecture for sm\_75 to sm\_89, 33.9 KB for sm\_90 and about 45 KB for sm\_100 and sm\_120.
- Seven architectures plus portable PTX make 260 KB, against 33 KB for one: about 7.9x.
- At 100 to 300 kernel instantiations, the plugin itself would be **10 to 25 MB**.
- The order-layer families never see a dtype, which keeps the instantiation count low.

The recommended layout:

- **A separate `pycauset-cuda13` package.** It always depends on `nvidia-cuda-runtime`, with cuBLAS and cuSOLVER as extras. The core wheel does not change.
- **The plugin is a plain C ABI library, with no pybind11.** Its wheel can then be tagged `py3-none`, so a release needs 2 files of 20 to 50 MB in all, not 8.
- **The repair tools must leave NVIDIA's libraries out:** `auditwheel --exclude` for `libcublas*` and `libcudart*`, and the matching delvewheel exclusion on Windows.
- **Bundling cuBLAS would not work:** it breaks PyPI's 100 MB file limit and fills the 10 GB quota in about 10 releases.

## Exactness and determinism

| Operation group | GPU result against CPU | What is needed |
| --- | --- | --- |
| Counts, links, intervals, ranks, materialise | identical bits | nothing new: integer arithmetic |
| Products with float vectors (fixed domain, one-digit eigensolver products) | identical bits | sums on int64 digit lanes or int8 tensor cores with int32 accumulators, recombined in integers |
| The pair test from points | identical only if built carefully | `-fmad=false` or `__dadd_rn` / `__dmul_rn` intrinsics (nvcc fuses multiply-adds by default, which changes near-cone answers), and a proven float32 filter |
| Dense `eigh`, `eig`, `svd`, GEMM, LU | never identical; eigenvectors agree only up to phase, and as subspaces for repeated eigenvalues | documented tolerance; tests compare by tolerance and subspace; cuSOLVER's deterministic mode (the default) for run-to-run repeatability |
| Float64 emulation (Ozaki) | not identical to native; can be more accurate | pinned mode and bit count, preset workspace; never inside factorizations without validation |
| Block solver's small dense steps (Eigen on the CPU) | identical if they stay on the CPU | keep them there until a decision is made |

**A choice for the maintainer: the pair test's definition.** Today the reference is the float64 expression, evaluated without fused multiply-adds. An alternative is to define the relation as the *exact* sign of dt^2 − |dx|^2, treating the stored float64 coordinates as exact numbers.

- It is even more independent of rounding, which is R2.md §2's goal.
- It is cheap: a float32 filter, then an exact 128-bit integer or expansion-arithmetic check for about one pair in a million.
- It removes the need to reproduce float64 rounding on every device.

It would change the CPU reference too, so it is a physics-and-policy decision, not an implementation detail.

## Measurements made for this report

Three questions the estimates depend on could be answered on a CPU, so they were measured (VM, 2026-12-15) rather than guessed. Throwaway scripts; points from the engine's own sprinkler (`MinkowskiDiamond`, seed 7, natural order).

### The float32 filter is necessary, and cheap

Every pair i < j of n = 2×10^4 (2×10^8 pairs) was classified three ways: the engine's float64 expression in its own operation order (checked bit for bit against the engine's `C` at n = 2,000), plain float32, and float32 with a margin. A pair is decided in float32 when |s| > 2^-24·(C1·(|dt| + Σ|dx|) + C2·(dt^2 + Σdx^2)), with s = dt^2 − Σdx^2 in float32; otherwise it goes to float64.

| Dimension | Margin (C1, C2) | Pairs sent to float64 | Wrong answers |
| --- | --- | --- | --- |
| 4D | none (plain float32) | 0 | 4 |
| 4D | 0.25, 0.25 | 3×10^-8 | 1 |
| 4D | 1, 1 | 1.7×10^-7 | 0 |
| 4D | 4, 8 | 6×10^-7 | 0 |
| 3D | 4, 8 | 1.1×10^-6 | 0 |
| 2D | none (plain float32) | 0 | 0 |
| 2D | 4, 8 | 1.3×10^-6 | 0 |

- **Plain float32 is wrong** for 2 pairs in 10^8 in 4D: about 10^4 wrong relations at n = 10^6, 10^6 at 10^7. This confirms R2.md §2.
- **With the margin (4, 8), nothing was wrong** in 6×10^8 pairs, and about one pair in a million needs float64: about 5×10^5 re-tests a pass at n = 10^6, which costs nothing.
- This is evidence, not proof. The constant must be derived (it depends on the coordinate range: |x| ≤ 1 in the diamond) and checked per spacetime.

### Tiles in natural order are almost never empty

| Set | Tile width | Empty | Full | Mixed |
| --- | --- | --- | --- | --- |
| 4D, n = 2×10^4 | 128 | 6.4% | 0.8% | 92.8% |
| 4D, n = 2×10^4 | 256 | 2.9% | 0.9% | 96.2% |
| 4D, n = 5×10^4 | 256 | 3.8% | 0.8% | 95.4% |
| 2D, n = 2×10^4 | 128 | 0% | 8.7% | 91.3% |

Skipping empty tiles saves almost nothing in time order. Points grouped by place (the order layer's planned cell tiles) would; that is a CPU and GPU research item alike, not a blocker.

### 4D links grow as about n^0.53 per element

| n | Links | Per element | `links()` on the VM |
| --- | --- | --- | --- |
| 5,000 | 243,103 | 48.6 | 0.01 s |
| 10,000 | 730,960 | 73.1 | 0.02 s |
| 20,000 | 2,161,987 | 108.1 | 0.09 s |
| 50,000 | 8,879,967 | 177.6 | 0.72 s |
| 100,000 | 25,705,673 | 257.1 | 5.5 s |

Extrapolated: about 9×10^8 links at 10^6 (3.5 GB of lists, fits a card) and 3×10^10 at 10^7 (120 GB, does not). The time grows faster than n^2 and steepens, so about an hour at 10^6 in RAM.

### The GPU-shaped counting kernel gives the engine's exact answer

The counting design (int8 0/1 tiles, int32 products, a masked histogram in the epilogue, nothing of size n^2 written) was written as a CPU prototype and compared with the engine's `interval_abundances()`.

- 256 × 256 output tiles in the upper triangle; for each, only the k-range that can contribute (between the tile's first row and last column), which keeps the work at n^3/6 instead of n^3/2.
- At n = 3,000, in 2D and 4D, the histogram matched the engine exactly in every entry. The k = 0 bin is the number of links (106,405 in 4D), so links come out of the same pass.
- **Memory traffic.** With bits kept packed in GPU memory and expanded in shared memory, the kernel reads about n^3 / (24T) bytes for tile width T. At n = 10^5 and T = 256 that is about 160 GB, 0.16 s at 1 TB/s, against about 0.5 s of tensor-core arithmetic on an RTX 4090. So the kernel is compute-bound, as the estimates assume.

### Closure products from points: the GPU layout gives the engine's answer bit for bit

A second CPU prototype was laid out the way a GPU kernel would be, and checked against the engine (`_matrix_block_multiply`, which runs `bit_closure_block` for `C - C^T`).

How the prototype works:

- It uses 128 x 128 tiles over the upper triangle only.
- It makes each tile's bits from the coordinates with the engine's own pair test (`MinkowskiDiamond::causality`, built without fused multiply-add).
- It multiplies the tile as 0/1 int8 by signed int8 digits of X, accumulating in int32 per tile and in int64 across tiles.
- It joins the digits once, at the end.

The cases were 4D sets at n = 3,000, 5,000 and 8,000 with w = 4, 8 and 16, and 2D sets at n = 3,000 and 8,000.

- **Integer X:** C X and (C - C^T) X equal the engine's results in every entry.
- **Float X:** the exact sum, rounded once, equals the engine's `exact=True` result in every entry. So the engine already returns the correctly rounded sum.
- **The Krylov one-digit mode:** results agree to 2-4e-15.
- **Plain float64 GEMM differs:** NumPy's GEMM gives a different value in 66% to 86% of the entries. A cuBLAS DGEMM route therefore cannot stand in for this product. The integer route is needed, and it is also the fast one on a GPU.
- **The float32 filter on the same tiles:** with margins C1 = 4 and C2 = 8, at n = 8,000, it got no bit wrong in 3.25e7 pairs. It sent 7e-7 of the pairs (4D) and 1.3e-6 (2D) to the float64 recheck.

**Traffic model** (T is the tile width, d the dimension, w the columns of X and D the int8 digits per value):

- **Pair test:** 3d + 1 operations per pair, or about 5d + 4 with the float32 filter's margin. Coordinates cost 2 T d 4 bytes per tile, which is about 96 operations per byte, so reading points never limits it.
- **The sums:** T² w D multiply-adds against T w D bytes of X digits, so T multiply-adds per byte.
- **Global traffic per direction:** about (n² / 2T)(8d + w D) bytes. That is about 0.56 TB at n = 10^6, w = 16 and D = 8, so streaming X becomes the bound at large w. Blocks of 256 rows halve it.

**Estimates at n = 10^6, w = 16, both directions** (arithmetic on published rates, not measurements):

- **RTX 4090:** the filter takes about 0.3 s, the int8 tensor work about 0.4 s and the X traffic about 0.6 s, so **0.6 to 1 s per pass**. Scaling the measured CPU route gives about 210 s on the 4-core VM.
- **H100, in native float64 without the filter:** 0.4 to 0.8 s per pass. Its 67 TF of float64 tensor throughput does not help the pair test, which is not matrix arithmetic.

### Where an eigensolver's time goes

This measures the engine's block Krylov-Schur solver (`CpuBlockKrylov.cpp`) on 4D sets, as the best of three runs. "Products" is the share of time spent multiplying by the matrix; "rest" is the basis and the projected problem. The block width is 1 below n = 32,768, as found in the first pass.

| n | eigenvalues | width | total | passes | products | rest |
| --- | --- | --- | --- | --- | --- | --- |
| 10^4 | 10 | 1 | 0.18 s | 39 | 81% | 0.03 s |
| 2 x 10^4 | 10 | 1 | 0.55 s | 39 | 83% | 0.10 s |
| 4 x 10^4 | 10 | 4 | 1.16 s | 16 | 77% | 0.27 s |
| 2 x 10^4 | 50 | 1 | 3.81 s | 193 | 61% | 1.50 s |
| 4 x 10^4 | 50 | 4 | 5.08 s | 53 | 58% | 2.15 s |
| 2 x 10^4 | 150 | 1 | 17.0 s | 439 | 31% | 11.8 s |

- **The products dominate for a few eigenvalues.**
- **For many eigenvalues, the small projected problem dominates.** Its cost grows as the cube of the basis size, not with n. At 150 eigenvalues it is mostly 440 complex Hermitian eigensolves of order about 316, at 22 ms each.
- **Moving the n x w block over PCIe each pass is negligible:** 64 MB at n = 10^6 and w = 4, about 2.5 ms.

**Estimates at n = 10^6, w = 4** (assuming the pass counts measured at n = 4 x 10^4 still hold):

- **CPU, bits in RAM:** about 35 s a pass, so about 9 minutes for 10 eigenvalues and about 31 minutes for 50.
- **H100 with the bits resident:**
  - Moving only the product gives about 2.6 s for 10 eigenvalues and 14 s for 50. The basis work on the CPU then outweighs the GPU product.
  - Moving the basis work too gives about 0.7 s and 4 s, another 3 to 4x.
- **RTX 4090:** the bits fit only up to about n = 6 x 10^5, so products come from points at 0.3 to 0.5 s a pass. Moving only the product captures most of the gain: about 8 s for 10 eigenvalues and 35 s for 50.

So on a data-centre card the whole Krylov loop should move. On a gaming card, the product alone is enough.

### The float32 filter, proven

The filter's margin is now derived from rounding-error bounds, not tuned. When it decides, it gives the engine's float64 answer (`dt > 0 && dt*dt > dx2`, without fused multiply-add) bit for bit; it does not merely approximate the real-number predicate.

Notation: u = 2^-24. dt and dx\_k are the float32 differences, A = fl(dt²), B = fl(Σ dx\_k²) and s = A - B.

M = (1 + 2^-16) · u · \[ 2ρ\_t|dt| + 2ρ\_x Σ|dx\_k| + b0·A + b1·B + u(ρ\_t² + (d-1)ρ\_x²) \]

- **The rule:** "related" if dt32 > 0 and s > M; "not related" if dt32 < 0 or s < -M; otherwise recheck in float64.
- **The coordinate range:** the diamond sprinkler gives t in \[0, 1) and |x| ≤ 1/2, so ρ\_t = 1 and ρ\_x = 1/2. Each spacetime sets its own ρ from its declared range; coordinates outside that range void the proof.
- **Without FMA, summing left to right:** b0 = 4 and b1 = d + 2 (4, 5 and 6 for d = 2, 3 and 4).
- **With FMA or any summation order:** b0 = b1 = d + 2.

The derivation, step by step:

1. **The sign of dt.** Rounding to nearest is monotone, so dt32 > 0 implies the engine's dt > 0, and dt32 < 0 rules out a relation. This holds even when denormals are flushed to zero.
2. **Coordinates rounded to float32** carry an absolute error of at most uρ/2.
3. **Subtraction** then has an absolute error of about uρ, not one relative to dt. This is why a margin made only of u·dt² terms cannot be proven, and why the linear terms appear.
4. **Squaring and summing in float32** follow the textbook γ\_n bounds.
5. **The engine's own float64 rounding** adds about 2^-29 relative to the float32 terms.
6. **The factor 1 + 2^-16** covers the higher-order terms, the float64 term and the rounding in computing M itself in float32.

The absolute term u²(...) makes flushing denormals to zero provably harmless, since flushing adds at most about 2d · 2^-126. The earlier constants (C1 = 4, C2 = 8) cover the leading terms but lack this absolute term, so they are not proven safe near zero. The derivation was done by hand; an exact rational-arithmetic check tested each step numerically.

Tests:

- **Adversarial pairs:** 10^8 per dimension (2D, 3D, 4D), each run in plain IEEE float32, with every operation flushing denormals, and with FMA. The pairs were:
  - within a relative 1e-17 to 1e-5 of the light cone;
  - exactly null in float64, including 2.2 x 10^7 exact ties in 2D;
  - nudged by ±3 ulps;
  - with dt from 5e-15 to 0.5;
  - scaled into the denormals. No pair was misclassified.
- **Tightness:** the worst observed error was 0.92 to 0.95 of M, so the bound is within about 5% of reality.
- **Exact check:** 10^5 pairs per dimension in rational arithmetic found no step exceeding its bound.
- **Recheck rate on sprinkled sets** (n = 2 x 10^4, 2 x 10^8 pairs, no errors):

| d | old (4, 8) margin | proven margin | proven, with FMA |
| --- | --- | --- | --- |
| 4D | 6.0e-7 | 2.85e-7 | 3.1e-7 |
| 3D | 1.06e-6 | 4.6e-7 | 4.7e-7 |
| 2D | 1.27e-6 | 4.85e-7 | 4.85e-7 |

The proven margin is tighter as well as safe: it sends about half as many pairs to float64.

A GPU build must keep five rules for the proof to hold:

- Round to nearest everywhere, including the float64 to float32 conversion (`cvt.rn.f32.f64`).
- No fast-math, TF32 or half precision.
- Either `-fmad=false`, or the FMA constants.
- The recheck must be the engine's exact float64 expression, in the same order and without FMA.
- Coordinates must stay within the spacetime's declared range.

### Links from points: a row-by-row algorithm, exact, with about n² work

The engine computes links (`order::links`, `Reduction.cpp`) by walking each row's future in label order and ORing each new link's future into a cover. Its work is the sum over links of (n - j)/64 word ORs: 1.08 x 10^10 at n = 10^5, growing about as n³. That is why it was extrapolated to about an hour at n = 10^6.

Two GPU-shaped routes were prototyped. Both give exactly the engine's links (the same CSR pointers and columns).

**Dense tiles, `C AND NOT (C·C > 0)`, with early exit:**

- Exiting per tile saves nothing: almost every tile holds a link, and a link must scan its whole interval. Links reach far, with a mean j - i of about 0.46n.
- Exiting per pair, with the middle of the interval searched first, does 2.8% to 3.8% of the n³/6 work.
- It needs C and C^T on the card: 125 GB at n = 10^6, and impossible at 10^7.

**From points, row by row (the better route):**

- For row i, the later points are taken in time order, in chunks of 64.
- A related j is a link exactly when no link of i found so far, and no uncovered j' earlier in the same chunk, precedes j.
- Rows are independent, and every decision is the engine's scalar pair test.
- It was checked against the engine on all 10,000 rows at n = 10^4, and on 300 sampled rows each at n = 2 x 10^4, 5 x 10^4 and 10^5.
- **Why it is exact:** if some k lies between i and j, then some link l of i lies at or below k, so l ≺ j, and l comes earlier in time than j. Testing in time order against the links found so far therefore yields exactly `C AND NOT (C·C > 0)`. Heuristics choose only the order in which candidate witnesses are tried, never a value.
- **Witness tests per row:** 5.1 x 10^3, 1.28 x 10^4, 3.3 x 10^4 and 6.7 x 10^4 for n = 10^4 to 10^5, growing about as n^1.05. That is 10 to 14 tests per related j when the link whose spatial direction is closest to j - i is tried first. Trying the most recent link first instead costs 58 to 160.
- Generating a row costs n/2 pair tests. Pruning grid cells that are provably outside the cone or provably covered saves about 1.5x at 10^5, rising to an estimated 2 to 3x at 10^7.
- Only about 10^-4 of witness tests fall near the light cone, so the proven float32 filter almost never falls back.

Estimates in 4D (not measurements):

- **Total pair tests:** about 1.3 x 10^12 at n = 10^6, and about 1.4 x 10^14 at 10^7.
- **On an RTX 4090:** 1 to 5 s at n = 10^6, and 1 to 3 minutes at 10^7, allowing for divergent early exits.
- **Memory:** the points take only 32 MB and 320 MB, and each row's link list fits in shared memory.
- **At 10^7 the output becomes the limit:** 3 x 10^10 links make 120 GB, streamed to the host in row blocks (about 5 s over PCIe 4, but it needs that much host RAM).
- **On the CPU:** a C++ version on 10 cores would do the same 1.3 x 10^12 tests in an estimated 2 to 4 minutes at n = 10^6, against the current hour.

Two things follow:

- **Phase 4 is less risky than the plan first said.** The algorithm is simple and exact, and light on memory.
- **The same algorithm should first land on the CPU** in R2's phase 0 ("tiled 4D links"), where it could make links about 15 to 30 times faster at n = 10^6 with no GPU at all.

## Exactness gates, dtype by dtype

The engine has 15 dtypes (`core/Types.hpp`); int128 is only an internal accumulator. Storage-tier dtypes compute in their compute dtype, and a GPU route must do the same.

How the atlas compares results today (`tests/atlas/atlas.py`):

- Integer and bit results must be equal.
- Float results pass within `tol·max(1, max|r|) + tol·|r|`. For products, tol is 1e-12 (float64 and complex128), 2e-5 (float32 and complex64) or 4e-3 (float16). For linear algebra it is 1e-8, 2e-3 or 5e-2.

Order-layer families are stricter: every route must give the same answer.

| dtype | GPU may compute in | Must equal the CPU | Overflow bound |
| --- | --- | --- | --- |
| bit | popcount on 64-bit words, or 0/1 int8 with int32 accumulation (tensor cores or DP4A) | always | int32 holds up to 2^31 - 1 terms |
| int8 | s8 x s8 with int32 accumulation, chunk partial sums added in int64 | always | up to 131,071 terms per int32 chunk; in general (2^31 - 1)/(max\|a\| max\|b\|), from guaranteed value bounds, never sampled ones |
| uint8, int16, uint16 | 8-bit digit slices recombined in int64 | always | up to 33,025 terms per chunk; the final value is checked against the result dtype |
| int32, int64, uint32, uint64 | int64 multiply-add, or 8-bit slicing with 128-bit recombination | always, and `OverflowError` where the CPU raises it | an exact 128-bit accumulator, then a fit check |
| float64 and complex128, order-layer products | the `ExactSum.hpp` fixed-point digits as int8 slices (or int64 lanes), lowered once with the same rounding | **always, bit for bit**, the one-digit Krylov mode included | n·2^bits ≤ 2^62 by construction |
| float64 dense (`matmul`, `inv`, `solve`, `eigh`, `eig`, `svd`) | native DGEMM and cuSOLVER; Ozaki emulation only by explicit opt-in, with mode and bit count pinned by the plugin, never inherited from the environment | never identical: within 1e-12 or 1e-8, eigenvectors compared as subspaces | not applicable |
| complex128 dense | ZGEMM; the 3M variant is forbidden, because it changes the error | as float64 | not applicable |
| float32, complex64 | FP32 with TF32 pinned off, since TF32 silently drops 13 bits; where the CPU accumulates in double, the GPU must too | within 2e-5 or 2e-3 | not applicable |
| float16 types | float32, which is their compute dtype on the CPU too | within 4e-3 or 5e-2 | 65,504 overflows to inf |
| pair test from points | the float64 expression without contraction (`__dmul_rn` and its kin, or `-fmad=false`), or the float32 filter with its proven margin and an exact recheck | always | not applicable |

Each row is gated by test suites run with the GPU route forced:

- **bit rows:** `test_order_routes.py`, `test_order_intervals.py` and `test_bit_products_exact.py`.
- **Integer and float rows:** the atlas cells, plus an overflow-boundary cell for the 64-bit integer types.
- **Pair test:** `test_order_points.py`.
- **Dense float64:** an error-bound test (γ\_k |A||B|), because a fixed 1e-12 becomes marginal around k = 10^4.

What this means for the planner:

- **It may choose the GPU by cost only on the rows marked "always".**
- **Dense float routes are a choice the user makes per call.** Choosing them by cost would make the answer depend on the route.
- **The float32 filter is allowed because it is a proof, not a guess:** it has a proven margin, and every uncertain pair is rechecked exactly.
- **No fallback:** a GPU error raises an exception, and the call never retries on the CPU.

## Every atlas operation, with a GPU verdict

The atlas's 47 operations, by family. "Not ported" means the CPU stays the only route.

| Operations | What limits them | GPU verdict | Why |
| --- | --- | --- | --- |
| `add`, `sub`, `mul`, `div`, `neg`, the scalar forms | one read per element: memory | Not ported | PCIe (25 GB/s) is slower than host RAM; only worth it if a device-resident matrix type ever exists |
| `and`, `or`, `xor`, `invert`, `eq`, `lt`, `ge_scalar` | memory | Not ported | same |
| R2's map family (`exp`, `log`, `sqrt`, …) | memory; float64 transcendental arithmetic | Not ported | same, and float64 maths is slow on gaming cards |
| `sum`, `max`, `min`, `norm`, `dot`, `trace`, `diagonal` | memory | Not ported | a relation count goes through the order layer instead |
| `matmul` of bits (`C @ C`), `matrix_power` of bits | integer arithmetic | **Yes**, phase 2 | exact on int8 tensor cores or popcount |
| `matmul` of int8 to int64 | integer arithmetic | Maybe, later | exact by byte slices on int8 tensor cores |
| `matmul` in float32 or complex64 | arithmetic | Yes, if the data is resident or n ≥ about 2,000 | gaming cards are fast at float32 |
| `matmul` in float64 or complex128 | arithmetic | Data-centre cards only | gaming float64 ≈ the CPU |
| `matvec`, `vecmat` of dense matrices | memory | Not ported | same as element-wise |
| `matvec` of bits, closures, points, links | the order layer's products | **Yes**, phase 3 | exact |
| `outer` | writing the result | Not ported |  |
| `inv`, `solve`, `det`, `slogdet`, `lu`, `cholesky`, `qr` | arithmetic | Data-centre float64; any card in float32 | last digits differ from LAPACK |
| `eigh`, `eigvalsh` | memory bandwidth in the reduction | **Yes**, phase 5 | gains even on gaming cards |
| `eig`, `eigvals` | arithmetic, partly sequential | Later, with care | a 2026 bug report on `Xgeev` |
| `svdvals`, `pinv` | arithmetic | Data-centre cards |  |
| `lstsq` | arithmetic | Not ported | NumPy uses `gelsd` and its cutoff; cuSOLVER has no `gelsd` |
| `export`, `getitem`, `save_load` | disk and Python | Not ported |  |

**Single precision is the gaming card's strength.** PyCauset already offers complex64 eigensolves (half the CPU time of complex128). A complex64 Pauli-Jordan spectrum on a gaming card runs at float32 speed, 50 to 100 times its float64 rate. Where single precision is enough for the physics, that is the cheapest big win for spectra, and a physics question for the maintainer.

## How each stack fits the shared-layer design

The engine's rule is one templated kernel per family, with the operation as a template argument of the innermost loop.

- **CUDA and HIP** compile the same C++20 templates in device code. A GPU family kernel can take the same functor types as the CPU one (marked `__host__ __device__`), so the rule carries over unchanged.
- **SYCL** also uses C++ templates, but with its own queues and memory model, and targeting NVIDIA or AMD needs a self-built compiler.
- **Vulkan and WebGPU** need shaders in GLSL or WGSL: no C++ templates, so every family and functor is written a second time. That breaks the one-kernel rule, and float64 and 64-bit atomics are optional features.
- **CuPy** is for exchanging arrays at the Python boundary (DLPack), not for hosting the engine's kernels. The engine is C++ and never calls into Python, and "no NumPy behind a PyCauset call" applies to CuPy in spirit.
- **What actually moves to the device** is small: the tile loops of the order layer's families. Lifting values onto digit lanes and lowering results (`ExactSum.hpp`, O(n·w) work) stay on the CPU. The dtype rulebook never needs device annotations, because map / zip / reduce are not ported.

## Staging stored and memory-mapped matrices

- **Windows already has the right reader.** On the explicit route, `core::RangeReader` reads 4 MB direct (unbuffered) pieces into its own buffers. If those buffers are allocated pinned, the disk's DMA lands in memory the GPU can copy from directly: no staging copy and no extra RAM traffic.
- **Linux** reads through the page cache today. R2's "explicit reads on Linux" item (O\_DIRECT) gives the same zero-copy path, so that one CPU item serves the GPU too.
- **The resident part** of a file (15.8 of 62.5 GB on the PC at n = 10^6) is copied from the mapping into a small ring of pinned buffers.
- **GPU memory adds to RAM.** For n ≈ 3 to 5×10^5 (5.6 to 15.6 GB of bits) on a 32 GB PC, the bits can be read from disk once and kept on a 16 to 24 GB card. Every later pass then runs from GPU memory: one disk pass instead of fifteen.
- **Wider blocks cost the GPU nothing while it waits for the disk,** so 16 or 32 vectors a pass would cut a top-10 solve from 15 passes to perhaps 6 to 8. But the eigensolver's values depend on its block width, which is why BLOCK\_EIGENSOLVER.md fixes w = 4 on every machine. A wider width only for GPUs would make results depend on hardware; a wider width everywhere slows CPU solves in RAM. A decision for the maintainer, shared with R2's "wider blocks" item.

## R3 engineering sketch

- **Code layout.** A CMake option `PYCAUSET_CUDA` builds a separate shared library, `pycauset_cuda`, from `src/gpu/`: `Device.cpp` (context, streams, memory budget), `families/Counts.cu`, `Products.cu`, `Points.cu`, `Ranks.cu`, and `Dense.cpp` (cuSOLVER and cuBLAS wrappers).
- **Interface.** `include/pycauset/gpu/Device.hpp` defines a versioned C struct of function pointers in both directions. The core hands the plugin its thread pool, memory governor, Ctrl-C tick and kernel log; the plugin hands back its family entry points. Loaded by absolute path from the extension's folder; a version mismatch raises.
- **Routes.** `order::Route` gains `gpu`. The planner takes it when the plugin is loaded, the user has switched it on, and the data fits the GPU budget. The kernel log records `order.route: gpu, ...` and `gpu.upload: bits, 5.6 GB`.
- **Residency.** A device copy of a relation's bits or points is held in the derived-value cache, keyed by storage and version, freed under GPU memory pressure, and announced above 64 MiB like an unplanned bit build.
- **Long runs.** Work is launched in batches of at most about 50 ms on one stream per call, with `core::LoopProgress` between batches. GPU errors raise a `PyCausetGpuError`; nothing falls back.
- **Tests.** The route-equality suite (`tests/engine/test_order_routes.py`) is parametrised over the GPU route: exact families must match bit for bit. The CI GPU job fails, rather than skips, if it finds no device. Dense routes get tolerance and subspace tests against LAPACK.
- **Benchmarks.** `benchmarks/causal.py --device cuda`, gated on the workloads as R2.md §4 asks.
- **Build.** CUDA 13.x, `CMAKE_CUDA_ARCHITECTURES` 75;80;86;89;90;100;120 plus PTX for the newest; a separate cibuildwheel job makes the `pycauset_cuda13` wheels; the core wheel is unchanged.

## A plan for R3

Each phase has a gate. Effort is in agent-weeks and is a rough guess.

1. **Phase 0, inside R2, CPU only, no GPU code.**
   - The real skew-symmetric spectrum solver (SKEW\_SPECTRA.md).
   - 4D links from coordinates, designed in tiles so a GPU port is mechanical.
   - A true block kernel for `C @ X` with a plain C.
   - The pair-test decision.
   - A one-page design note on GPU-memory residency and the plugin's C function table.
2. **Phase 1, go or no-go, 1 to 2 weeks on a modern NVIDIA card.** Three throwaway benchmarks:
   - interval abundances on int8 tensor cores against plain popcount, n = 2×10^4 to 10^5;
   - the 4D points closure product with the float32 filter: throughput, the fraction of pairs that fall back, and exact equality with the CPU;
   - cuSOLVER `Xsyevd` / `heevd` at n = 10^4 and 2×10^4, float64 and complex128.

   Go if counting is at least 20x the PC's 10-core CPU at the same n, and the points product at least 30x. Dense spectra go ahead if they reach 3x on the card, otherwise they are offered for data-centre cards only.
3. **Phase 2, plugin and the counting family, 3 to 5 weeks.** Build, wheels, CI, device memory budget, Ctrl-C ticks, the C function table; intervals, abundances, BD layers and `C @ C` with fused histograms.
4. **Phase 3, products, 3 to 4 weeks.** Resident stored bits, points and link lists behind `matrix_block_multiply`; the planner learns the GPU route; route-equality tests extended to the GPU.
5. **Phase 4, links and ranks from points, 4+ weeks, research.**
6. **Phase 5, dense spectra, 2 to 4 weeks.** The SJ and entanglement pipeline on the card, opt-in, with a documented tolerance.
7. **Later.** HIP for AMD, several GPUs, Grace Hopper and MI300A tuning.

## Effort for each R3 phase

These are estimates. They are based on two comparable pieces of work in this repository:

- **The order layer** (M1 to M4e): 9 PRs, 146 files, +6,368 / -1,673 lines, in about 2 days.
- **The operator-layer steps 1 to 5c:** 9 PRs, +3,928 / -8,580 lines.

One PR is roughly one agent session of 300 to 800 changed lines. Agent containers have no GPU, so every GPU measurement needs your card over Remote Control, a rented card or a GPU CI runner.

| Phase | Agent sessions | Your review (hours) | Main risks |
| --- | --- | --- | --- |
| 0. CPU preparation in R2 (skew solver, tiled 4D links, block `C @ X`, the pair-test decision) | 6 to 10 | 10 to 16 | 4D links is research; the pair-test definition changes the CPU reference |
| 1. Go / no-go benchmarks (3 throwaway kernels) | 3 to 5 | 3 to 5, plus 1 to 2 days at a card | no GPU in agent sessions |
| 2. The plugin and the counting family (build, CI, wheels, cancellation, C table) | 8 to 12 | 15 to 25 | nvcc with MSVC on CI; GPU CI cost; the boundary between two libraries |
| 3. Products (resident bits, points, links; the planner route) | 6 to 9 | 10 to 15 | residency in the derived-value cache; matching the digit lanes bit for bit |
| 4. Links and ranks from points | 8 to 15 or more | 15 to 30 | lower since the row-by-row prototype and the proven filter (see Measurements); divergent early exits on the GPU; output size at 10^7 |
| 5. Dense spectra (cuSOLVER, opt-in, with tolerances) | 4 to 6 | 8 to 12 | tolerance policy; eigenvector subspace tests; little gain on gaming cards |

**Phases 0 to 5 total about 35 to 57 agent sessions and 60 to 100 hours of your review.** Phase 4 was the least certain. The exact row-by-row links prototype and the proven float32 filter have since lowered its risk, so it may land near the low end.

## Your card: a GTX 1060

Your PC's recorded specs (Windows test notes, 11 December) are an i9-10850K (10 cores, AVX2), 32 GB of RAM and Windows 11. Those notes do not name the GPU, but the old R2 roadmap names a GTX 1060 (Pascal, sm\_61). Its spec-sheet figures for the 6 GB model:

- **Compute:** about 4.4 TFLOP/s in float32, and about 0.14 TFLOP/s in float64 (1/32 rate).
- **Integer:** about 17 TOPS of int8 through DP4A. It has no tensor cores.
- **Memory:** 6 GB at 192 GB/s, on PCIe 3.0 x16 (about 12 GB/s).

**What CUDA supports on it:** CUDA 13 dropped Pascal. CUDA 12.x still compiles for sm\_61, although 12.8 and 12.9 mark it deprecated. CUDA 12.9 covers every card from Pascal to Blackwell. PyTorch has announced that its CUDA 12.6 builds, which still cover Pascal, end with release 2.15.

**What it can and cannot speed up, against your own CPU** (estimates, not measurements):

- **Products from points:** maybe 10x. The float32 filter would run at about 50 to 90 G pairs/s, against an estimated 5 G pairs/s on the i9.
- **Counting** (`C @ C`, interval abundances): maybe 3 to 6x, through DP4A. Bits fit in memory only up to n of about 2.5 x 10^5. Larger sets stream over PCIe 3, which caps the gain.
- **Float64 dense algebra and eigensolvers:** about 4x slower than the i9, which peaks near 0.6 TFLOP/s in float64. It gives nothing here.

**What it can test:**

- Every exact family, through its DP4A and popcount paths, compared bit for bit with the CPU.
- The plugin's build, loading and packaging on Windows.
- Cancellation, and staging out-of-core matrices over PCIe.

**What it cannot test:**

- Tensor-core routes (these need sm\_75 or later).
- CUDA 13 builds.
- Float64 performance.
- Any data-centre figure in this report.

What this means for the plan:

- **Phase 1's performance verdict needs a modern card for a day or two,** rented by the hour from a cloud provider. The 1060 can serve as the correctness card.
- **The cheapest way to keep it useful** is to build the first plugin with CUDA 12.9 (sm\_61 to sm\_120) and move to CUDA 13 when the 1060 is retired.
- **The cost of that choice:** CUDA 12 packages and a toolkit that NVIDIA is winding down for Pascal. This is added to the decisions below.

## Decisions for the maintainer

- [ ] **Development hardware.** Your card is a GTX 1060. Choose between building the first plugin with CUDA 12.9, which keeps the 1060 as a correctness card, and starting on CUDA 13, which needs an RTX 20-series card or newer (an RTX 3060 12 GB or better covers development). Either way, rent a modern card for phase 1's numbers.
- [ ] **Target users.** Gaming cards on desktops, clusters with data-centre cards, or both. This report assumes both, with integer-first kernels for gaming cards and float64 dense work mainly for clusters.
- [ ] **The pair test's definition:** float64 expression as today, or the exact sign.
- [ ] **Dense GPU results:** accept a documented tolerance, opt-in per call.
- [ ] **Packaging:** option A, the `pycauset-cuda13` plugin wheel.

## Open questions to measure before trusting the numbers

- The popcount rate per SM on sm\_89, sm\_90 and sm\_120 (the figure used is a recollection).
- Whether 1-bit tensor-core instructions still run fast on Blackwell, including RTX 50.
- A proof of the float32 filter's constant, per spacetime (the fallback fraction is now measured, below).
- Real cuSOLVER `eigh` timings on an RTX 5090 with CUDA 13.4's two-stage solver (a QuantEcon benchmark, PR 69, was found but not read).
- Which cuSOLVER routines honour float64 emulation.
- How 4D links grow beyond 10^5 (measured to 10^5: about n^0.53 per element).
- Kernel launch and synchronisation overheads under Windows' display driver model.

## Notes for future agents

**CPU findings from this report's benchmark run** (VM, 2026-12-15). These are not GPU work but worth a bug catalog row each:

- `C @ M` with a dense n × w matrix M converts C to dense float64 and runs GEMM: 4.7 s at n = 2×10^4 for any w, n^2·8 bytes of memory. A plain C has no block kernel; `_matrix_block_multiply` loops w single products. Only the lazy closure `C − C.T` has one (`cpu.matvec.bit_closure_block`).
- Dense float64 GEMM at n = 4,096 ran at 127 GFLOP/s against NumPy's about 195 on the same machine (5 runs, consistent).
- `eigh(iD)` at n = 4,096 took 63 s against 10.3 s for `eigvalsh(iD)`; NumPy's `eigh` at n = 3,000 matched PyCauset. So the cost is LAPACK's own vector computation, not a PyCauset slowdown; the real skew solver cuts it.
- The eigensolver uses 4-vector passes only from n ≥ 32,768: n = 2×10^4 took 40 single-vector passes, n = 5×10^4 took 16 four-vector ones.
- Chain ranks and layers scale worst with threads: 1.5 to 1.8x on 4 cores, against 2.5 to 2.9x for the other kernels.
- In this cloud container, CMake's FetchContent gets HTTP 403 on GitHub archive URLs. Clone Spectra and pass `-Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DSPECTRA_INCLUDE_DIR=...`. A 4-core build takes 7 minutes.

**Where things are.**

- The order layer seam: `include/pycauset/order/Families.hpp`, `Relation.hpp`, `src/order/families/`; the planner in `src/order/RelationMatrix.cpp`.
- The block product: `include/pycauset/math/LinearAlgebra.hpp:104-116`; the solver in `src/compute/cpu/CpuBlockKrylov.cpp`.
- Exact sums: `include/pycauset/math/ExactSum.hpp` (`kOneDigit` for the eigensolvers).
- The pair test: `CausalSpacetime` in `include/pycauset/causet/Spacetime.hpp`; the AVX2 body in `src/causet/Spacetime.cpp`; the whole project (CMakeLists.txt:61, so every float kernel, which means a GPU port needs -fmad=false throughout) is built with `-ffp-contract=off`.
- The entry functions call the CPU kernels directly (`pycauset::cpu`, `include/pycauset/compute/cpu/CpuSolver.hpp`); there is no device interface or dispatcher (a GPU return adds one).
- The parked code and why: `experimental/cuda/README.md`.

## Sources

Researched 2026-12-15. Items marked "recollection" or "unmeasured" in the text were not confirmed from a primary page.

- Hardware: [RTX Blackwell architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), [B300 specifications](https://glennklockwood.com/garden/processors/B300), [Ozaki-II with FP8, Table I (B200, B300, Rubin)](https://arxiv.org/html/2603.10634v2), [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/), [AMD MI300](https://amd.com/en/products/accelerators/instinct/mi300.html), [Arc Pro B60 float64 measurements](https://arxiv.org/html/2610.26945v1).
- Float64 emulation: [cuBLAS emulation blog](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/), [new FP64 algorithms in cuBLAS (Nov 2026)](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/), [Ozaki scheme II](https://arxiv.org/html/2504.08009v1), [Accurate products, inaccurate inverse](https://arxiv.org/html/2611.31030).
- Eigensolvers: [GPU tridiagonalisation, H100 timings](https://arxiv.org/html/2410.02170v1), [multi-GPU eigensolvers](https://arxiv.org/html/2511.16174), [cuSOLVER docs](https://docs.nvidia.com/cuda/cusolver/index.html), [cuBLAS docs](https://docs.nvidia.com/cuda/cublas/), [Xgeev bug report](https://forums.developer.nvidia.com/t/a-bug-in-cusolverdnxgeev-with-repeated-zero-eigenvalues/386688), [ChASE](https://ar5iv.labs.arxiv.org/html/2205.02491), [GPU LOBPCG (MAGMA)](https://library.eecs.utk.edu/files/ut-eecs-14-731.pdf).
- Bits and counting: [1-bit tensor cores and XOR deprecation (ccglib)](https://arxiv.org/pdf/2505.03269), [CUTLASS Blackwell instruction kinds](https://docs.nvidia.com/cutlass/4.7.0/media/docs/cpp/blackwell_functionality.html), [TriBIT triangle counting](https://arxiv.org/pdf/2612.11591), [Bit-GraphBLAS](https://arxiv.org/abs/2201.08560), [GPU transitive reduction](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3583792/), [Onesweep radix sort](https://arxiv.org/abs/2206.01784v1), [Parallel LIS](https://arxiv.org/pdf/2208.09809).
- Memory and transfer: [CUDA unified memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html), [HMM](https://developer.nvidia.com/blog/simplifying-gpu-application-development-with-heterogeneous-memory-management), [GPUDirect Storage requirements](https://docs.nvidia.com/gpudirect-storage/o-direct-guide/gpudirect-storage-requirements.html), [nvCOMP](https://developer.nvidia.com/nvcomp), [RTX 5090 PCIe scaling](https://techpowerup.com/review/nvidia-geforce-rtx-5090-pci-express-scaling/single-page.html), [pageable vs pinned on RTX 4090](https://forums.developer.nvidia.com/t/bandwidth-test-of-pageable-memory-is-mush-different-in-2-computer/355919).
- Stacks and packaging: [CUDA 13.0 release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/), [CUDA minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html), [CUDA EULA](https://docs.nvidia.com/cuda/pdf/EULA.pdf), [cuda-toolkit wheel](https://pypi.org/project/cuda-toolkit/), [nvidia-cublas wheel](https://pypi.org/project/nvidia-cublas/), [JAX installation](https://docs.jax.dev/en/latest/installation.html), [PyPI storage limits](https://docs.pypi.org/project-management/storage-limits), [PEP 825](https://peps.python.org/pep-0825/), [ROCm release notes](https://rocm.docs.amd.com/en/latest/about/release-notes.html), [GROMACS on SYCL](https://arxiv.org/html/2405.01420v1), [Ginkgo](https://ar5iv.labs.arxiv.org/html/2011.08879), [GitHub runner pricing](https://docs.github.com/en/billing/reference/actions-runner-pricing), [DLPack](https://dmlc.github.io/dlpack/latest/python_spec.html).
- Causal sets: [Cunningham and Krioukov, Causal Set Generator and Action Computer](https://arxiv.org/abs/1709.03013), [Cunningham's thesis](https://arxiv.org/abs/1805.04463), [Surya, X, Yazdi, SJ in de Sitter](https://arxiv.org/abs/1812.10228), [entanglement in de Sitter](https://arxiv.org/abs/2008.07697), [Keseman, Muneesamy, Yazdi](https://arxiv.org/abs/2111.05879), [Surya 2025, interval spectrum](https://arxiv.org/abs/2510.19403), [Cunningham and Surya, MCMC](https://arxiv.org/abs/1908.11647), [Eichhorn, Mizera, Surya, spectral dimension](https://arxiv.org/abs/1703.08454), [Homšak and Veroni, Schwarzschild](https://arxiv.org/abs/2404.11670), [Glaser, computer simulations of causal sets](https://arxiv.org/abs/2306.09904), [QuantumGrav](https://github.com/ssciwr/QuantumGrav).
