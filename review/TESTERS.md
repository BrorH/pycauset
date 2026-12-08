# Tester briefs (docs-only Agent testers; round 23, session 22)

Copy the package first (`cp -r python/pycauset <scratch>/pkg/`), give each tester its own
directory, and replace the paths below. Every finding is re-run by the session before acting.

## Rules for every tester
- You are testing **PyCauset**, "NumPy for causal sets", a Python package with a C++ engine. You
  are an outside user: you may read **only** the documentation, at /home/user/pycauset/documentation/
  (guides/, docs/ the API pages, internals/), plus README.md, and `help()` / docstrings. **Do not read
  anything else in /home/user/pycauset**: no src/, include/, tests/, review/, tools/, python/ source files.
- Run Python as `cd $WORK && PYTHONPATH=<scratch>/pkg python ...`, where $WORK
  is your own directory, given below. It has a private copy of the package. Do not modify the package or
  build anything. Keep your scripts and every file you create inside $WORK. PyCauset's own temporary
  files go to its default place; delete the files you saved yourself when you are done.
- The machine has 15 GB of RAM, 4 cores, and ~60 GB of free disk, shared with two other testers. Never
  write more than 25 GB of files at a time. No plots and no browser windows (no `plt.show()`; matplotlib
  only with the Agg backend, if at all).
- NumPy is the oracle for values and dtypes, except where the documentation says PyCauset deliberately
  differs ("Differences from NumPy", "Value Bounds", "Lazy Evaluation"). A documented difference is not
  a bug, unless the docs are wrong about it.
- Known issues, do not report again: the -0.0 / +0.0 sign family (structural zeros under negated views);
  complex infinities (nan vs inf in complex parts); `uint64 [2**63, 2] @ int64` raising "no integer dtype
  holds both"; `vector.T @ vector.T` shapes (1 x 1 @ 1 x 3); `sum` of many 0.1 being ~300 ulps from NumPy's
  pairwise sum; block writes into causal matrices being slow; `pc.ones(n)` for vectors being slow; integer
  column sums ~3x NumPy; a write into `2 * H` with an inf diagonal giving a bad error; complex `max`/`min`
  nan order; `v.T[v.T > 0]` raising; a percolation set losing its seed on save/load; `MinkowskiDiamond(d)`
  for d >= 14; eigenvalue multiplicities within tol; temporary files left behind by a killed process.
- What counts: a **wrong value** (vs NumPy or vs the docs), a wrong dtype, a crash (segfault, abort,
  hang), a call that makes the machine unusable (memory or disk exhausted), a misleading error, or the
  docs saying something the package does not do. Also note speed that is far worse than NumPy (>10x) for
  the same work.
- For each finding: a **minimal self-contained reproducer** (a few lines), what you expected (NumPy's
  output or the doc's sentence, quoted with its file), what you got, and how you checked. Re-run every
  reproducer before reporting it. Report at most ~15 findings, most serious first. Also report briefly
  what you covered that found nothing.
- Work for about 60 minutes of wall-clock time, then stop and report.

## A: random programs against NumPy
Write a differential fuzzer: random small matrices and vectors (n 1 to ~40, sometimes
rectangular) of every class and dtype, views (transpose, conjugate, scalar factors, negation,
windows, chains), random chains of 1-4 operations (element-wise arithmetic with scalars and
arrays, comparisons, matmul, sums along axes, min / max, norms, det, inv, solve, eig*, astype,
indexing, assignment, copy, save / load), each compared with NumPy on the exports (values and
dtype). New seeds every round. Values at the ends of the ranges: near the int64 limits, 2^53,
2^63, the float maximum and minimum, subnormals, inf and nan. Bucket the failures, minimise one
reproducer per bucket, check each against the documented differences.

## B: a causal-set physicist's workflows
Read Causal Sets, Analyzing a Causal Set, Pauli-Jordan, Linear Algebra Operations, Examples,
Saving and Loading Data, Storage and Memory and Performance Guide, then:
- sprinkle into every documented spacetime, n = 100 to ~20,000, and check the scaling laws;
- count relations, links, chains and intervals;
- build the Pauli-Jordan operator and its spectrum (± pairs, zero trace), with both the dense
  solvers and `eigvals_arnoldi`;
- the propagators, matrix powers, transitive closure and reduction;
- save / load and seeds;
- time each step against NumPy.

## C: large sizes and out of core
Read Storage and Memory, Performance Guide, Saving and Loading Data, Advanced Usage, internals/Out
of Core and internals/Memory and Data.
- Sprinkle n = 50,000 up to about RAM size.
- Run sums, `C @ v` with int / float / complex64 / complex128 vectors, `(C + C.T) @ v`,
  `(2 * C) @ v`, `C.T @ v`, `v @ C`, scalar views, element-wise operations, save / load, and int64
  values near 2^40-2^62 (overflow must raise).
- Check each value independently.
- While each call runs, a background sampler reads MemAvailable, PSI, and the time a 16 MB
  allocation takes, every 0.5 s.
- Also check Ctrl-C during a long call, and temporary files after `del` and at exit.
