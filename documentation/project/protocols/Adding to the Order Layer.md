# Protocol: Adding to the Order Layer

**Status:** authoritative for causal-set code. The architecture is
[[internals/Order Layer|Order Layer]]; read it first.

**Objective:** a new spacetime, a new question, a new way of holding a relation or a faster
route that works with everything else at once and cannot change an answer.

Why this protocol exists: the matrix engine grew one combination at a time, and every
combination was its own path with its own bugs ([[project/protocols/Adding Operations|Adding Operations]]
records that history). The order layer is built so that each addition is one piece: a producer,
a consumer, a capability. This page is how to keep it that way.

## Which piece are you adding?

| you want | you add | you do not touch |
|---|---|---|
| sprinkling into a new spacetime | a **space** (§1) | families, producers, the planner's code |
| a new question about causal sets | a **family** (§2) | spaces, producers |
| a new way of holding a relation | a **representation** with its producer (§3) | families, spaces |
| a faster route for an existing family | a **capability** and a **shortcut** (§4) | the generic route, other families |

If an addition seems to need changes in two columns at once, stop and write down why in the
design record (`review/features/ORDER_LAYER.md`) before writing code: it usually means a missing
capability.

## 1. A space

1. Write the scalar pair test `precedes(u, v)` first. It is the definition: every other form must
   give exactly its answer. Begin it with the time-key comparison (Minkowski's dt > 0) so that
   natural labelling holds by construction.
2. Sampling with the volume element, the volume, the dimension.
3. `row_test` in both directions, with the same floating-point operations in the same order as
   `precedes` (the build compiles with `-ffp-contract=off`; never use a fused multiply-add in one
   and not the other).
4. Optional capabilities: box bounds (conservative, with a margin for the pair test's rounding;
   answer "unknown" whenever unsure), a dominance chart, a Minkowski chart.
5. A name and parameters for the file payload.
6. Add it to the conformance suite's list. It must pass: `row_test` equals `precedes` on random
   and near-null pairs, both directions; box bounds never wrong; time key; sampling uniformity
   (fixed seeds); a save and load round trip.
7. The pair test's measured cost goes to the planner through the conformance run; nothing to
   write by hand.

A space with no closed-form pair test (geodesics) is still a space: its sprinkle builds stored
bits once, announced, and keeps the points as an embedding.

## 2. A family

1. Write down the question exactly, including ties and empty sets, and its NumPy (or plain
   Python) reference for small sets.
2. Choose its compute domain (bits, count or fixed) and its schedule (any order, label order,
   rows on demand, rows and columns). A family whose arithmetic is not exact in its domain does not belong in
   this layer.
3. Write the generic consumer over row blocks (and cell tiles if the schedule is "any order"),
   templated on the tile form and the vector width, picked once per call. It must work for every
   representation without knowing which one it reads.
4. Lift and lower through the shared domain functions; never read an operand's dtype or view
   yourself.
5. Tests: the generic route against the reference on small exhaustive sets and random ones, for
   every representation; the family's entry in the routes-equality suite.
6. Bind it, document it (docstring, API page by the generator), and add it to the families table
   of [[internals/Order Layer|Order Layer]].

## 3. A representation

1. The scalar `pair(i, j)`: its definition.
2. The row-block producer (required), cell tiles (optional), the file payload, and `restrict`
   if it can restrict itself more cheaply than through bits.
3. The capabilities it has and its measured costs (bytes per row block, pairs per second).
4. Tests: conformance (tiles equal `pair`), then the routes-equality suite runs every family on it
   with no new family tests.

## 4. A shortcut

A shortcut is allowed only where it changes the complexity (n log n instead of n², or skipping
most pairs), not for a constant factor: constant factors go into the generic consumer, where every
representation gains.

1. Name the capability it uses, and add the capability to the space or representation, not to
   the family.
2. Its answer must equal the generic route's exactly. Exact domains make that possible in any
   order of summation; if your shortcut cannot be exact, it is not a shortcut of this layer.
3. Add it to the routes-equality suite and to the planner's route list with a cost estimate.
4. Measure it on the workloads against the generic route and record the numbers in the design
   record.

## 5. Gates (all must pass before the commit)

| gate | requirement |
|---|---|
| conformance | every space and producer equals its scalar definition |
| routes | every family x representation x route equals the generic stored route exactly |
| oracle | the generic route equals NumPy (or the plain reference) on small sets |
| suites | `tests/order`, `tests/engine` and `tests/blockmatrix` pass, in both lazy modes |
| workloads | the workload timings (sprinkle, eigensolve, links, chains at scale, in RAM and out of core) do not get slower outside a recorded decision |
| docs | [[internals/Order Layer|Order Layer]] updated (tables and "Where it lives"); docstrings and API pages for anything public |

## 6. Forbidden

- A kernel per representation x question pair: add a capability or improve the generic consumer.
- A dtype-specific route or a family that reads dtypes: dtypes are lifted and lowered at the edge.
- A second definition of a relation: a faster test that can disagree with the scalar pair test.
- Floating-point accumulation in a family (the answer would depend on the route).
- A route chosen by cost that changes a value. The planner may choose by cost only because
  every route gives the same answer.
- Writing into a relation. Edits make a new relation.
- Caching outside the derived-value cache, building a derived value silently above the
  announcement thresholds, or a fallback that hides a missing capability.

## See also

- [[internals/Order Layer|Order Layer]]
- [[project/protocols/Adding Operations|Adding Operations]]
- [[project/protocols/Adding Types|Adding Types]]
- [[internals/DType System|DType System]]
