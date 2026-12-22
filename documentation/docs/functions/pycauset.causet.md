---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.causet

```python
pycauset.causet(order=None, *, matrix=None, spacetime=None, validate=True, labels=None)
```

A causal set built from a causal matrix or a poset string.

The same as `pycauset.CausalSet(...)`. `pc.causet(C)` builds the set from a causal matrix `C`
(the same as `matrix=C`), and `pc.causet("a < b, b < c")` from relations written by hand (a
poset string; the rules are in Notes). A sprinkled set is made by its spacetime:
`pc.spacetime.MinkowskiDiamond(4).sprinkle(n, seed=1)`.

## Parameters

* **order** (*causal matrix or str*): A causal matrix (see `matrix`), or a poset string (Notes: a string with at least one relation symbol), which sets the order and the labels.
* **matrix** (*causal matrix or None*): The order as a causal matrix: a square PyCauset matrix or 2-D array (NumPy, nested lists) of 0 and 1, 1 where element i precedes element j. It must be naturally labelled: relations above the diagonal only (`natural_labelling` relabels one that is not). PyCauset uses the strict relation (x < y): set diagonal entries (the reflexive x <= x) are dropped with a `PyCausetWarning`.
* **spacetime** (*a region from pycauset.spacetime, or None*): Only recorded (`c.spacetime`, and the dimension `pauli_jordan` takes by default): the set has no coordinates. The 2-D causal diamond by default.
* **validate** (*bool*): Check that the matrix is a strict partial order (reflexive-free, antisymmetric, transitive; O(n^3) bit operations). False trusts it: on a matrix that is not an order the results are not defined (`longest_chain` and `layers` assume transitivity and can return a chain `is_chain` rejects; `links` raises ValueError).
* **labels** (*sequence of int or str, or None*): With a matrix: the elements' labels by index (n distinct integers or n distinct strings), kept as `c.labels`; for example the labels `natural_labelling` returns. `range(n)` by default.

## Returns

* **CausalSet**: The causal set.

## Raises

* **TypeError**: An integer for `order` (a sprinkle is `spacetime.sprinkle(n)`), `spacetime` of another type, `matrix` not 2-D data.
* **ValueError**: No order, the order given twice, a `matrix` that is not square or has values other than 0 / 1, relations below the diagonal, or one that is not a partial order (transitive: every relation of a relation's relation). A poset string with a claim that is not `A < B` (an empty claim, a missing name), with a cycle (`a < b, b < a` or `a < a`: the message names it), or given with `labels`.

## Notes

A poset string writes a causal set by hand, one relation at a time, such as
`"a < b, b < c, a < d"` (the guide "Causal Sets from a Poset" has examples). The rules:

1. A claim is `A < B`, `A > B` or `A = B`: `A` and `B` name elements (any text without a
   comma or a relation symbol; a name means the same element everywhere in the string).
2. A claim can be a chain, `A < B < C ...`: each pair of neighbours is a relation.
3. Commas separate claims.
4. Spaces are ignored.
5. Elements are numbered in the order their names first appear.
6. If every name is an integer, the integers are the indices, counted from 0: `"1 < 3"`
   has 4 elements, and 0 and 2 have no relations.
7. `A = B` makes them one element, named by the one that appears first (or the lower
   number).
8. The relation is strict: PyCauset uses `x < y` everywhere, and the causal matrix has a
   zero diagonal. `<=`, `>=`, `≤` and `≥` are read as `<` and `>`, with a
   `PyCausetWarning` saying so.
9. The relations that follow are added (`a < b, b < c` gives `a < c` too). A cycle
   (`a < b, b < a`, or `a < a`) raises `ValueError`.

The set is relabelled naturally (earlier elements first, the order of appearance kept where
the relations allow it), and `c.labels[k]` is the name of the element at index `k`: a string,
or, for integer names, the integer (`range(n)` when the integers are already a natural
labelling). To name an element with no relations, write `x = x`. The string is read into an
n x n array first, so it is meant for sets of up to some thousands of elements.

## Examples

```python
import pycauset as pc

# From a causal matrix: 0 < 1 < 2 and 0 < 3 (the strict relation: a zero diagonal)
d = pc.causet([ [0, 1, 1, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0] ])
assert pc.sum(d.C) == 4

# From a poset string: the relations that follow (a < c) are added
p = pc.causet("a < b, b < c, a < d")
assert list(p.labels) == ["a", "b", "c", "d"] and pc.sum(p.C) == 4
```

## See also

* [[docs/functions/pycauset.causal_matrix.md|pycauset.causal_matrix]]: a bit-packed strictly upper triangular matrix
* [[docs/functions/pycauset.pauli_jordan.md|pycauset.pauli_jordan]]: the Pauli-Jordan matrix of a causal set
* [[docs/functions/pycauset.plot.md|pycauset.plot]]: a causal set's Hasse diagram
* [[docs/functions/pycauset.save.md|pycauset.save]]: write a .pycauset file
* [[guides/Causal Sets.md|Causal Sets]]
* [[guides/Causal Sets from a Poset.md|Causal Sets from a Poset]]
