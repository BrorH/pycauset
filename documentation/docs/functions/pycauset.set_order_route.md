---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.set_order_route

```python
pycauset.set_order_route(route)
```

Force the route causal sets of stored points take, or give the choice back to the planner.

A set of stored points (`spacetime.sprinkle`) answers order questions from its points, and
the planner builds the causal matrix's bits where they pay (the iterative eigensolvers in 3D
and 4D, readers with no route over points). This switch overrides that, for tests and
benchmarks. It is process-wide, and returns the previous route, to restore it.

## Parameters

* **route** (*str*): `"auto"` (default): the planner decides. `"points"`: never build the bits by choice (a reader with no route over points, such as `np.asarray(c.C)` or a dense eigensolver, still builds them). `"points-rows"`: as `"points"`, without the 2D dominance chart (rows made from the points). `"bits"`: build the bits (no notice) the first time an order operation reads the set, and read them.

## Returns

* **str**: The previous route.

## Notes

The decisions of a traced call (the `pycauset.<op>` functions such as `pc.matmul` and
`pc.eigvalsh`, not operators or `CausalSet` methods) are in the IO trace
(`set_io_trace(True)`): `last_io_trace()["kernels"]` lists
`"order.route: points, dominance chart"`, `"order.route: points, rows"` or a forced
route where a call read a set's points, `"order.plan: ..."` where the planner chose to
build the bits, and `"order.build: bits, planned"` or `"order.build: bits, on read"` where
they were built (on the calling thread; a build on a worker thread is not listed).

Every route gives the same values, bit for bit; only the time and memory differ.

## Examples

```python
import pycauset as pc

c = pc.spacetime.MinkowskiDiamond(2).sprinkle(2000, seed=1)
before = pc.set_order_route("points-rows")
s = pc.sum(c.C)
pc.set_order_route(before)
assert s == pc.sum(c.C)
```

## See also

* [[docs/functions/pycauset.set_io_trace.md|pycauset.set_io_trace]]: record the route each call took
* [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]] : sets of stored points and their routes
