# Drawing causal sets

The causal set builder is a page in the browser for small causal sets: place points, draw
relations (or let light cones decide them), and see the order as you go. It works on a phone
too.

- **On the documentation site:** <a href="../../builder/">open the builder</a>. Nothing to
  install; copy the Python code it writes.
- **From Python:** [`pc.draw()`](../docs/functions/pycauset.draw.md) opens the same page and
  returns the set you send back.

```py
# (not run by the docs check: each call waits for the page)
import pycauset as pc

c = pc.draw()                                                     # draw from scratch
c = pc.draw(pc.spacetime.MinkowskiDiamond(2).sprinkle(20, seed=1))  # start from a sprinkle
c = c.draw()                                                      # edit a set you have
```

## Two ways to make the order

- **Drawn relations.** Add points, then drag from an earlier element to a later one with
  *Relate*. The order is the transitive closure of what you draw, so draw the links only. A
  relation that would make a cycle is refused. Elements are numbered upwards (natural
  labelling: `i < j` whenever `i` precedes `j`), lower points first among those free.
- **Light cones.** The points live in the 2D causal diamond of
  [`MinkowskiDiamond(2)`](../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md), and
  `x < y` when `y` is in the future light cone of `x`. Drag a point and its relations follow.
  Sent to Python, this is a set of stored points ([[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]],
  "Sets of stored points") whose order the engine computes.

Switching from light cones to drawn relations keeps the order, as drawn links.

## What it shows

- the Hasse diagram (the links), with a longest chain highlighted, and every relation on request;
- the layers, coloured by rank;
- the past and future of a selected point, and the interval between two (Shift+click, or the
  "tap two points" option on a phone), with the light cones in light-cone mode;
- the counts: elements, relations, links, the longest chain, layers, the relation fraction and
  the Myrheim-Meyer dimension;
- the causal matrix (hover a cell to name the pair; dark cells are links);
- the Python code of the set, ready to copy.

*Load a matrix* takes a 0 / 1 matrix in any labelling (`[[0, 1], [0, 0]]`, Python's `True` /
`False` too) and draws its Hasse diagram in layers. *Undo* and *Redo* go back and forth
(Ctrl+Z, Ctrl+Shift+Z). Away from Python, the page keeps the last set in the browser.

The counts on the page are computed in the browser, for display; the set you get from
`pc.draw` or from the code is the engine's.

## See also

- [[guides/Causal Sets|Causal Sets]]
- [[guides/Visualization|Visualization]]
