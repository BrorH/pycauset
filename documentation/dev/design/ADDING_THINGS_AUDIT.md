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

## The open items, and what became of them

The first pass fixed documentation only and listed eleven items that needed code or a decision.
The same PR then did them (Bror, 2026-12-21: "fix these things").

1. **The atlas and the read gate in CI.** Done. `ci.yml` (Linux) runs the whole atlas
   (4 processes, about 2.5 min) and the read gate on bool, int8 and float64 against the committed
   snapshot (about 8 min). Found on the way: read counts depended on the engine's thread timing
   (one cell read 2.0 alone, 8.0 beside other processes), so the gate now runs on one engine
   thread and the snapshot was regenerated so (33,615 cells). Even there a few counts vary
   between runs (matvec of a bool triangle, transposed: 2.4, 3.0, 4.0), so CI fails a cell that
   passed and now reads past 2.5, a new cell past 2.5, or a cell it can no longer measure (an
   operand in a mapped file under memory pressure, which used to pass unseen). A second full run
   and the CI subset both pass against the snapshot.
2. **A past-the-memory column in the atlas.** Done (2026-12-22): the `disk` cells
   (`tests/atlas/past_memory.py`, Adding Operations §6). A deliberate off-by-one in the explicit
   writes' last partial unit made 528 of 1,872 disk cells wrong while the RAM atlas and
   `test_out_of_core.py` passed.
3. **Axis reductions of bits on the explicit read route.** The Windows PC thread confirms and
   fixes it (Windows only).
4. **`check_dispatch.py`'s `TRAIT`.** Done: the element types are read from `visit_dtype`, and
   `SWITCH` matches any qualifier (`case D::INT8:` escaped it).
5. **`PersistentObject.cpp`'s element-size switch.** Done: `rules::element_bits` (DtypeRules.hpp)
   replaces it, with a C++ test against `sizeof` and a Python test that the C++ dtype tables
   agree with `dtypes.NUMPY_EXPORT`.
6. **Mixed-pair cells by name.** Done: derived from every two-operand matrix op in the binary,
   elementwise, bitwise, compare and product groups (39 ops, was 15). The new cells found one
   engine bug and two reference mistakes:
   - `clip(a, lo, hi)` folded its three dtypes left to right, and PyCauset's float32-with-float64
     rule made the fold depend on the order (`clip(f32, i32, f32)` float32, `clip(f32, f32, i32)`
     float64), and a scalar bound took `a`'s dtype instead of being weak against the matrices.
     Fixed by `values_dtype` (BinaryFunctions.hpp), which groups by kind before combining.
   - `logaddexp` of float32 with float64 was judged against float64 values rounded to float32;
     PyCauset computes at the result's precision, and near 0 the function cancels (44 ulp). The
     atlas now also takes NumPy's function on the operands in the result's dtype.
   - `where_scalar`'s condition was read as a number by the reference (`Op.condition2`).
7. **Comments that contradict the rules** (Gather.hpp, DerivedCache.hpp, DERIVED_CACHE.md). Done.
8. **Order Layer's space contract against the C++ names.** Done: a paragraph maps them
   (`generate_point`, `causality`, coordinate 0; `box_relation` not built). Public API Contract
   lists the spacetimes `r2` has.
9. **"The Python layer is thin".** Decided and written in Adding Operations ("What the Python
   layer may do"): arguments, dtypes and warnings, never a loop over values or NumPy.
10. **NumPy's own warnings.** Decided (Warnings & Exceptions): a warning NumPy itself raises keeps
    NumPy's category and message; PyCauset's own carry a PyCauset category, and engine warnings
    now point at the user's line.
11. **R2.md and `cumsum`.** Decided: `cumsum` is in R2, built by a fresh thread as the first
    operation through the revised protocol, logging what the documents missed.

## How to keep it true

Once per release, a fresh agent builds one new thing from the documents alone and logs every
guess; the same PR fixes the documents (`documentation/project/protocols/Docs Dogfooding.md`,
the log `documentation/dev/DOGFOOD_LOG.md`; Bror, 2026-12-21). cumsum (PR 332, 15 gaps) was the
first round.

The protocol's §1b is the list to extend: a PR that adds a system an operation must use (a new
gate, a new route, a new registry) adds its row, with what catches a miss. A system whose row says
"nothing" is a candidate for a check in `tools/`.
