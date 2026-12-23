# Drawing causal sets

The causal set builder is a page in the browser for small causal sets: place points, draw
relations (or let light cones decide them), and see the order as you go. It works on a phone
too.

- **On the documentation site:** <a href="../../builder/">open the builder</a>. Nothing to
  install; copy the causal matrix it shows.
- **From Python:** [`pc.build()`](../docs/functions/pycauset.build.md) opens the same page and
  returns the set you send back.

```py
# (not run by the docs check: each call waits for the page)
import pycauset as pc

c = pc.build()                                                    # draw from scratch
c = pc.build(pc.spacetime.MinkowskiDiamond(2).sprinkle(20, seed=1))  # start from a sprinkle
c = c.build()                                                     # edit a set you have
```

## Drawing

With a mouse:

- **double-click** the background to add a point, **drag** a point to move it;
- **right-drag** from one point to a later one to relate them;
- **double-click** a point or a relation to delete it;
- **click** a point for its past and future, **Shift+click** a second one for the interval
  between them; a click on the background or **Esc** clears the selection;
- **scroll** to zoom about the pointer, or use the magnifiers at the top right (or **+** and
  **-**); **drag** the background to pan; *Reset zoom* (or **0**) goes back.

On a phone: double-tap to add, drag to move, double-tap and drag from a point to relate it,
double-tap or hold a point or a relation to delete it, tap a point and then another for their
interval, and pinch to zoom. The drawing fills the screen; the tab bar at its foot (a rail at
the side when the phone is turned) opens *Create*, *View* or *Results* as a sheet under it,
which shrinks the drawing rather than covering it, and a tap on the same tab or a swipe down
shuts it. The counts sit in a chip on the drawing. The **?** on the
drawing lists the gestures. The arrows at its top left undo and redo (Ctrl+Z, Ctrl+Shift+Z),
and the bin clears the drawing (which can be undone). On a wider screen the tabs on the drawing's
left, right and bottom edges fold the bars there away. Away from Python, the page keeps the last set in the
browser.

## Spacetime: none, or one whose light cones give the order

The switch at the top left says where the order comes from.

- **No spacetime** (the default). The order is the transitive closure of the relations you draw,
  so draw the links only. A relation that would make a cycle is refused. The box under the switch
  takes a causal matrix or a poset string (see *Create* below).
- **Spacetime**, for now the 2D Minkowski diamond. The points live in the causal diamond of
  [`MinkowskiDiamond(2)`](../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md), and
  `x < y` when `y` is in the future light cone of `x`. Drag a point and its relations follow; a
  point outside the diamond is drawn red until it is moved in. *Sprinkle* places that many points
  in it uniformly at random. Sent to Python, this is a set of stored points
  ([[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]], "Sets of stored points") whose
  order the engine computes.

The switch never changes a set's order. Going from a spacetime back to no spacetime brings back the
relations drawn before; with none drawn, the light cones' links become the drawn relations. Going to
a spacetime keeps the set only if every point is inside it and the light cones give exactly its
relations; otherwise the page asks first (*Start empty* or *Cancel*), and the spacetime starts
empty; Undo brings the set back. A loaded set (a file
or a share URL) opens in the mode it was saved in, whatever the switch showed: a set of points in
the 2D diamond in Spacetime, anything else with no spacetime.

## Labels

Elements are labelled upwards, in natural labelling (`i < j` whenever `i` precedes `j`; lower
points first among those free), so moving a point past another relabels them. With *Keep when
moved* (under *Labels*) each point keeps its label and a new point takes the next one. Switching it on or off never
changes a label by itself: with it off, the labels follow the natural labelling from the next
change to the drawing. Kept labels need
not be natural; the counts then show *Natural labelling* crossed, and *Force natural labelling* under it starts again from the natural
labelling. A set sent to Python carries kept labels as `c.labels` (in Python, as there,
indices follow the natural labelling).

## View

The bar under the drawing groups what it shows; a filled toggle is on.

- *Labels*: show the labels, and *Keep when moved* (see above).
- *Grid*: show a grid (a square grid, or the null lines of the diamond with light cones), and
  *Snap* points to it.
- *Highlight*: the longest chains (each in its own colour; off at first), the layers (coloured by rank) and
  the light cones of the selected point (with a spacetime).
- *Relations*: the *Links* only, or *All* relations.

## Results

On the right: the counts (elements, relations, links, the longest chain, layers, the relation
fraction, the Myrheim-Meyer dimension, whether the labelling is natural, and the past, future or
interval of the selection),
the causal matrix (hover a cell to name the pair; dark cells are links), and the matrix as
nested lists. *Copy matrix* copies just those lists, in the labels shown:

```py
[[0, 1, 1],
 [0, 0, 1],
 [0, 0, 0]]
```

which `pc.causet` takes as it is, or, with kept labels that are not natural, through
[`pc.natural_labelling`](../docs/functions/pycauset.natural_labelling.md) first.

Under the matrix, the *poset string* writes the set as text, `a < b < c, a < d, e = e`, the
form `pc.causet` reads ([[guides/Causal Sets|Causal Sets]]): the links as chains, `x = x` for
an element with no relations, and the names from a poset string the set was loaded from (else
the labels, which as integers are the indices).

*Create* takes either relations or a matrix, and says which it reads as you type: a poset
string, relation pairs such as `[(0, 1), (1, 2)]` as
[`pc.synthetic.poset`](../docs/functions/pycauset.synthetic.md) takes them, or a 0/1 causal
matrix in any labelling (Python's `True` / `False` too). It draws the Hasse diagram in layers. A poset string is read by the same rules as `pc.causet` (`<=` and `>=` are
read as `<` and `>`, with a notice that the relation is strict) and numbered as `pc.causet`
numbers it. A matrix's labelling is kept when *Keep when moved* (under *Labels*) is on. *Load .pycauset file*, under "or" at the foot of the left bar, opens a
causal matrix (`pc.save(c.C, path)`) or a causal set (`c.save(path)`) in its own numbering: a
set of points in `MinkowskiDiamond(2)` with its light cones, any other from its matrix. The
page checks the file's checksums and refuses anything else. Under the button the page shows where the drawn set came from (the file, or the
share URL it was opened from) until another set replaces it.

When the set is empty the right side shows only "Results appear once the set has a point." and
*How to use this page*, a six-step tour of the page (also under **?**).
*Save causal set* (top right) and *Save matrix* (beside *Copy matrix*) download `.pycauset` files of the set: its causal matrix,
the file `pc.save(c.C, path)` writes, and the set, the file `c.save(path)` writes (with kept
labels or a poset string's names, and from light cones the points). Load them with
[`pc.load`](../docs/functions/pycauset.load.md). The page writes them itself, so this works on
the documentation site too; the test suite checks its files byte for byte against the engine's.
Each file notes where it was drawn: "Drawn in the online causal set builder" from the
documentation site, "Drawn with pc.build()" from a `pc.build` session (`pc.info(path)["drawn"]`).
A set `pc.build` returns carries the same note as `c.drawn`, kept through `pc.save`, `pc.load`,
copies and pickles, unless you sent back the set you started from unchanged (it then keeps its
own). It is a debugging aid, never read by PyCauset: `c.drawn = None` removes it before a save.

*Share URL* copies a URL of the builder on the documentation site that opens the set: its
points, relations, mode, kept labels and names travel in the URL itself (after the `#`, so no
server sees them). Positions are kept to a millionth when that changes neither the order nor the
labelling, otherwise exactly, so the URL always opens the same set.

The counts on the page are computed in the browser, for display; the set you get from
`pc.build` or from the matrix is the engine's.

## See also

- [[guides/Causal Sets|Causal Sets]]
- [[guides/Visualization|Visualization]]
