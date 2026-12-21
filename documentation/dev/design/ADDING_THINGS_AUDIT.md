# Can a newcomer add an operation? An audit of the "how to add" documentation (2026-12-21)

**Question (maintainer, 2026-12-21):** with the dtype layer, the operator layer, indexing and the
memory / disk system all built in the last weeks, is it written down how an operation (or a
dtype, a structure, a spacetime, a public helper) is added *with all of them*? Or are there rules
that live only in code, design notes and old threads, so that the next contributor (human or
agent) cannot see them and goes back to hand-written, per-case code?

## How it was tested

Three fresh agents, given only `CLAUDE.md` and told to follow the documentation it points to,
each planned additions and listed (a) every rule they followed with its source, (b) every
decision they had to guess, (c) every contradiction or dead path. Nine additions in all:

| Addition | Shape |
|---|---|
| `logaddexp(A, B)` with `out=` | two-operand element-wise |
| `nanvar(A, axis, ddof)` on bits and on disk | reduction, per line |
| `lstsq` past the memory, with a triangular shortcut and a cache | linear algebra, out of core |
| `A[rows, cols]` and its assignment, every structure and view, on disk | indexing, writes |
| `cumsum(A, axis)` | no family fits |
| `bfloat16` | new dtype |
| `BandedMatrix<T>` | new structure with a parameter |
| a de Sitter 1+1 space and "number of maximal elements" | order layer |
| a public NumPy export helper | Python surface |

Their findings were then checked by hand against the code, the CI workflows and the check tools.

## What we found

**The operator layer is well documented; the memory and disk system is invisible from the
protocol.** Adding Operations explained families, functors, algebras and the rulebook well:
every agent got those right. It said nothing about the memory plan (`Cost` / `core::Plan`,
`budget::Claim`), the read gate and stored-order reads, the access planner, the explicit read
and write routes, `core::Destination` (`out=`), lazy operands, `ensure_unique(runs)` for writes,
or `block::tilewise` for grids. Before this audit the protocol mentioned *budget*, *plan*,
*ReadGate*, *RangeReader*, *RangeWriter*, *Destination* and *tilewise* zero times. Agents found
some of them only by reading neighbouring entry functions, and the ones who did not find them
would have written an entry that passes every test the protocol asks for and misbehaves past the
memory. The worked example (`taylor_cos`) also left out the grid line that every real
element-wise entry has.

**Two of the gates the protocol calls mandatory are not run by CI.** `pytest tests/atlas` and
the read gate (`python -m tests.atlas.reads`) are local only (`pyproject.toml`'s `testpaths` are
`tests/engine` and `tests/blockmatrix`). Since PRs merge themselves once CI is green, these
gates are kept only when the author runs them. The protocol did not say so.

**The atlas is narrower than "every combination".** Its `file` cells are a few KB in the
plain view only: they never pass the memory and never take the explicit route (Windows,
64 MiB and up), so this week's whole subject has no correctness matrix. It has no NaN / inf /
extreme values, silences warnings, runs mixed dtypes and mixed structures only for a hard-coded
list of names in `enumerate_cells`, and reports the `written-out` path without failing it.

**Two operations of nine already existed** (`logaddexp`, `lstsq`, paired fancy indexing). The
protocol had no "check first" step.

**Hidden catalogues.** Two-operand functions have a catalogue (`BinaryFn`, `kFns` in
BinaryFunctions.cpp, `binary.py`'s `FUNCTIONS`) like the map functions' `MathFn`; only the
latter was documented. A dtype also has C++ tables (`Types.hpp`, `numpy_dtypes.hpp`,
`MatrixTraits.hpp`, `PersistentObject.cpp`, `scalar_args.hpp`, `numpy_import.hpp`, the atlas's
tolerances) that Adding Types did not list. A structure is also taught to `Pattern.hpp`,
`StructureResolver.hpp`'s `ResultStructure`, the reader's patterns in `Values.hpp`,
`DerivedAlgebra.hpp` and seven files of `case Structure::` switches.

**Stale or wrong statements** (each was found by an agent who trusted it):
- CLAUDE.md and the protocols index described Adding Operations as "normaliser + kernels"; there
  is no normaliser (also listed in Codebase Structure).
- `minmax_lanes` "in Reductions.cpp", `SumOf` / `ExtremesOf` "in Reductions.cpp": both in
  ReduceAccumulators.hpp.
- Warnings & Exceptions said to pass `stacklevel`; the protocol forbids it, and
  `_internal/warnings.warn` exists to replace it.
- Architecture said `__array_ufunc__ = None`; it is `ufuncs.array_ufunc`.
- Python Internals said to add a name to `_extra_exports`, which does not exist.
- "a new binding: gen_stub.py": `gen_stub.py` writes only the classes; function signatures in
  `__init__.pyi` are written by hand.
- the binding for every new operation "in bind_math.cpp": reductions are in bind_core.cpp; the
  Bindings table did not list element-wise math for bind_math.cpp, nor bind_order.cpp at all.
- `Algebra::conj` described as true / false: it is an int with a meaning for -1.
- Adding Types sent structure rules to "Adding Operations §3" (they are §5) and named
  `persistence._ELEMENT_BITS` (it is `container._ELEMENT_BITS`).
- Order Layer's gates named `tests/order`, which does not exist.
- tools/README.md did not list `check_dispatch.py`, `check_memory.py`, `check_pr_rules.py`,
  `check_docs_style.py` or `speed_gate.py`.

## Fixed in this PR (documentation only)

- Adding Operations: §0 "Before you start" (exists already? in the plan of record?); §1b, a
  table of every system an operation touches besides its functor (dtypes, structure, views,
  Ctrl-C, bits, grids, memory plan, stored-order reads, disk routes, `out=`, lazy operands, writes,
  derived values, the kernel log, warnings, the GIL, the Python surface, vectors, Windows), each
  with what to do, where it is described and **what catches a miss**; the grid line in the
  worked example; the two-operand catalogue; the gates table with a CI column, the read gate,
  `check_memory`, `check_pr_rules`, the scale test and lint; "What the atlas does not see"; a
  longer definition of done.
- Adding Types: the shared places a structure must teach; the C++ dtype tables; the read gate and
  a past-the-memory test as gates; the wrong references.
- The stale statements above, in CLAUDE.md, the protocols index, Architecture, Bindings &
  Dispatch, Codebase Structure, Order Layer, Python Internals, Warnings & Exceptions and
  tools/README.md.

## Open: needs code or a decision (not done here)

1. **Run the atlas in CI**, at least the changed operations' cells (`tests.atlas.cell` takes a
   list), and the read gate on Linux. Without it the correctness gate is an honour system under
   merge-on-green.
2. **A past-the-memory column in the atlas** (one size above a small `set_memory_limit`, every
   view, and the explicit routes forced on with `_set_explicit_reads` / `_set_explicit_writes(2)`).
   This week's goal has no correctness matrix today.
3. **Axis reductions of bits on the explicit read route**: `ReduceAccumulators.hpp:1130` raises
   "bits read from a file with explicit reads have no route" for every axis reduction but `sum`
   (Windows, a causal matrix past the memory). Reported by an agent; to confirm on Windows.
4. **`check_dispatch.py`'s `TRAIT`** lists element types by name (`float16_t|complex_half`): a new
   element type escapes the count. Match on the rulebook's own type list instead.
5. **`PersistentObject.cpp`'s element-size switch** counts any dtype it does not list as 64 bits;
   the C++ dtype tables have no agreement test like Python's `test_the_dtype_tables_agree`.
6. **Mixed-pair cells by name** (`enumerate_cells`): derive them from the op's group instead.
7. **Comments in code that contradict the rules**: Gather.hpp's header speaks of "the dynamic
   casts" and of an element-by-element fallback; DerivedCache.hpp's header says "scalar results"
   while D.4 (objects) is built, and DERIVED_CACHE.md's status says D.4 is open.
8. **Order Layer's space contract** names `sample(rng, n)`, `precedes`, a time key and
   `box_relation`; the C++ has `generate_point`, `causality` and no box bounds. Public API Contract
   still says `pycauset.spacetime` is "the Minkowski diamond".
9. **"The Python layer is thin, no logic"** (Adding Operations §1) against `reductions.py`, which
   computes `var`'s divisor, warnings and dtypes and builds `nanmean` from `nansum`: say where
   such logic is allowed, or move it.
10. **A NumPy `RuntimeWarning` case** (`nanvar` of an all-NaN line) against the rule that every
    warning has a PyCauset category: decide which wins.
11. **R2.md §0** lists `cumsum` in scope while freezing new functions; the protocol's "no family
    fits" path does not say which wins.

## How to keep it true

The protocol's §1b is the list to extend: a PR that adds a system an operation must use (a new
gate, a new route, a new registry) adds its row, with what catches a miss. A system whose row says
"nothing" is a candidate for a check in `tools/`.
