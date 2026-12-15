# Causal Sets from a Poset

!!! note "Coming in R2"
    Poset strings are part of the next release (R2) and are not in the version you install
    today: there, `pc.causet` takes a number or a causal matrix only. The examples on this page
    show R2's behaviour; they are not run against this release.

A causal set is a partially ordered set (a poset). For a small one you have in mind, you can write its relations as text, as a *poset string*, and
[`pc.causet`](../docs/functions/pycauset.causet.md) builds the set:

```text
>>> import pycauset as pc
>>> p = pc.causet("a < b, b < c, a < d")
>>> p
<CausalSet n=4>
>>> p.labels.tolist()
['a', 'b', 'c', 'd']
>>> p.C
TriangularMatrix([[0, 1, 1, 1],
                  [0, 0, 1, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=bool)
```

`a < c` was not written, but it follows from `a < b` and `b < c`, so it is in the set.

A set from a poset is a causal set like any other: every method and plot works on it. Its
Hasse diagram draws each element at the height of the longest chain below it, with a line for
each link (a relation with nothing in between), here with the names written beside the points:

```text
import pycauset as pc

p = pc.causet("a < b < d < f, a < c < d, c < e < f")
fig = pc.plot_hasse(p, marker_size=16, line_width=2)
fig.update_traces(selector=dict(mode="markers"), mode="markers+text", text=p.labels.tolist(),
                  textposition="middle right")
fig.show()
```

![The Hasse diagram of a < b < d < f, a < c < d, c < e < f](../docs/assets/gallery/poset_hasse.png){ width="360" }

## The rules

1. **A claim is `A < B`, `A > B` or `A = B`.** `A` and `B` name elements. A name is any text
   without a comma or a relation symbol, and it means the same element everywhere in the string.
2. **A claim can be a chain**, `A < B < C ...`. Each pair of neighbours is a relation, so
   `a < b < c` says `a < b` and `b < c`.
3. **Commas separate claims.**
4. **Spaces are ignored.** `a<b` and `a < b` are the same, and so are `top node` and `topnode`.
5. **Elements are numbered in the order their names first appear.** `c.labels[k]` is the name of
   the element at index `k`.
6. **If every name is an integer, the integers are the indices**, counted from 0. `"1 < 3"` has
   four elements, and 0 and 2 have no relations.
7. **`A = B` makes them one element**, named by the one that appears first (or by the lower
   number).
8. **The relation is strict.** PyCauset uses `x < y` everywhere: nothing precedes itself, and
   the causal matrix has zeros on its diagonal. `<=` and `>=` (and `≤`, `≥`) are read as `<`
   and `>`, with a `PyCausetWarning` to remind you.
9. **The relations that follow are added for you.** Other than that, the string is taken as you
   wrote it, except that a cycle such as `a < b, b < a`, or `a < a`, is not an order and raises
   `ValueError`, naming the cycle.

After reading the string, PyCauset numbers the elements so that earlier ones come first (a
natural labelling), keeping the order the names appeared in where the relations allow it. The
names follow their elements.

## Examples

### Chains and `>`

A claim can run in either direction, and a chain says several relations at once:

```text
>>> q = pc.causet("top > middle > bottom")
>>> q.labels.tolist()
['bottom', 'middle', 'top']
>>> q.relation_fraction()
1.0
```

`bottom` comes first because it precedes the others, although its name appeared last.

### One element, two names

```text
>>> e = pc.causet("a < b, c = a, c < d")
>>> e.labels.tolist()
['a', 'b', 'd']
>>> e.C
TriangularMatrix([[0, 1, 1],
                  [0, 0, 0],
                  [0, 0, 0]], dtype=bool)
```

`c` is another name for `a`, so `c < d` says `a < d`.

### An element with no relations

Write `x = x` to name an element that is related to nothing:

```text
>>> pc.causet("a < b, c = c").n
3
```

### Integers as indices

When every name in a poset is an integer, the integers are the elements' indices, and numbers you do not
name are elements with no relations. Here the elements are renumbered so that earlier ones come
first, and `labels` gives each one's original number:

```text
>>> r = pc.causet("2 < 0, 0 < 1")
>>> r.labels.tolist()
[2, 0, 1]
>>> pc.causet("1 < 3").n
4
```

### What raises

```text
>>> pc.causet("a < b, b < a")
Traceback (most recent call last):
    ...
ValueError: poset string: the relation has a cycle (b < a < b), so it is not an order and no labelling is natural
>>> pc.causet("a < b,")
Traceback (most recent call last):
    ...
ValueError: poset string: claim 2 is empty: a claim is A < B (or a chain A < B < C ...), with a name on each side of every <, > or =; write A = A to name an element with no relations
```

A string with no relation symbol at all, such as `"10"`, is not a poset string: `pc.causet`
reads it as a number of elements and raises `TypeError`.

## Size

The string is read into a dense n x n array, so it is meant for sets of up to some thousands of
elements. For larger orders, build the causal matrix directly
([[guides/Causal Sets|Causal Sets]]).

## See also

- [[guides/Causal Sets|Causal Sets]]: sprinkling, and causal sets from a causal matrix
- [[docs/functions/pycauset.causet.md|pycauset.causet]]: every argument
