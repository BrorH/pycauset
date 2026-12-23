# Visualization

To look at a causal set, draw it. PyCauset makes [Plotly](https://plotly.com/python/) figures,
interactive in a notebook or a browser, which you can save as a web page or change with any
Plotly method. The first one puts each element at its spacetime coordinates:

```pycon
>>> import pycauset as pc
>>> c = pc.spacetime.MinkowskiDiamond(2).sprinkle(3000, seed=42)
>>> fig = c.plot_embedding()
```

`fig.show()` displays it (below the cell in a notebook, in a browser tab from a script), and
[`pc.show(c)`](../docs/functions/pycauset.show.md) draws and displays in one call.
`fig.write_html("diamond.html")` saves a self-contained page that opens anywhere.

There are three pictures of a causal set, and the three plotters are also methods of the causal
set (`c.plot_embedding()`, `c.plot_hasse()`, `c.plot_causal_matrix()`); `pc.plot` and `pc.show`
are functions only:

| function | what it draws |
|---|---|
| [`plot_embedding`](../docs/functions/pycauset.plot_embedding.md) | the elements at their coordinates, coloured by time |
| [`plot_hasse`](../docs/functions/pycauset.plot_hasse.md) (and [`plot`](../docs/functions/pycauset.plot.md)) | the links, at the coordinates or in layers |
| [`plot_causal_matrix`](../docs/functions/pycauset.plot_causal_matrix.md) | the causal matrix as a heatmap |

[`pycauset.vis`](../docs/pycauset.vis/index.md) lists their keyword arguments. Larger sets are
sampled: see [Large sets](#large-sets).

## The embedding

[`plot_embedding`](../docs/functions/pycauset.plot_embedding.md) places each element at its
coordinates, time up, and draws the outline of the region:

![3000 elements in the 2D Minkowski diamond](../docs/assets/gallery/diamond_embedding.png)

*3000 points in the 2D diamond. Colour is the time coordinate; the white outline is the diamond.*

`show_relations=True` also draws a faint line between every two related elements, which shows
how much of the diamond each element can reach:

```pycon
>>> small = pc.spacetime.MinkowskiDiamond(2).sprinkle(150, seed=7)
>>> fig = small.plot_embedding(show_relations=True)
```

A 3D diamond is drawn in three dimensions. A 4D one cannot be, so the plot shows the first
three axes, $t$, $x$ and $y$, and warns that it left out $z$:

```pycon
>>> c4 = pc.spacetime.MinkowskiDiamond(4).sprinkle(500, seed=1)
>>> fig = c4.plot_embedding()
```

![A 4D diamond, first three axes](../docs/assets/gallery/diamond_4d_embedding.png)

A set built from a matrix has no coordinates, so it has no embedding; draw its Hasse diagram
instead.

## The Hasse diagram

[`plot_hasse`](../docs/functions/pycauset.plot_hasse.md) draws only the links, the relations
with nothing in between, so the skeleton of the order shows instead of a solid mass of lines.
[`pc.plot(c)`](../docs/functions/pycauset.plot.md) draws the same, and is the quickest look at
any causal set:

```pycon
>>> fig = pc.plot(pc.spacetime.MinkowskiDiamond(2).sprinkle(80, seed=7))
```

![Hasse diagram of an 80-element sprinkle](../docs/assets/gallery/diamond_hasse.png)

A set with no coordinates, such as one from
[`pc.synthetic`](../docs/functions/pycauset.synthetic.md), is drawn in layers instead: the
elements with nothing before them at the bottom, and each other element one row above the
highest element before it.

```pycon
>>> fig = pc.plot(pc.synthetic.product_order((4, 4)))
```

## The causal matrix

[`plot_causal_matrix`](../docs/functions/pycauset.plot_causal_matrix.md) draws `C` as a
heatmap, a bright cell where the row's element precedes the column's. The elements are in time
order, so every bright cell is above the diagonal, and how full the triangle is shows the
dimension: in 2D about half of all pairs are related, in 4D about a tenth
([[guides/Analyzing a Causal Set|Analyzing a Causal Set]]).

```pycon
>>> fig = pc.spacetime.MinkowskiDiamond(2).sprinkle(120, seed=7).plot_causal_matrix()
```

![Causal matrix heatmap](../docs/assets/gallery/causal_matrix.png)

`color_scale=` takes any Plotly colour scale, such as `"Greys"` for print.

### In the terminal

A bool matrix prints as 0 and 1. For a quick picture in a terminal,
[`pc.set_bool_print("blocks")`](../docs/functions/pycauset.set_bool_print.md) prints it as a
grid instead, a filled cell for 1 and a dot for 0:

```pycon
>>> previous = pc.set_bool_print("blocks")
>>> print(pc.spacetime.MinkowskiDiamond(2).sprinkle(6, seed=247).C)
· ██████████
· · · · ████
· · · ██████
· · · · · ██
· · · · · ·
· · · · · ·
```

<!--
```python
pc.set_bool_print(**previous)
```
-->

The call returns the setting it replaced, and
[`pc.set_bool_print(**previous)`](../docs/functions/pycauset.set_bool_print.md) puts it back.
`one="#", zero="."` draws the grid in plain ASCII.

## Large sets

A browser cannot draw millions of points, so each plotter has a limit: 50,000 elements for
`plot_embedding`, 500 for `plot_hasse` and 2,000 rows for `plot_causal_matrix`. Above it, it
draws a random sample, the same one every time for the same set, and warns that it did.
`max_points=` sets another limit, and `force=True` draws everything:

```pycon
>>> big = pc.spacetime.MinkowskiDiamond(2).sprinkle(5000, seed=12345)
>>> fig = big.plot_hasse(max_points=200)
```

A Hasse diagram of a sample draws the links between the sampled elements, so its lines are not
links of the whole set; the figure's title says so.

## Figures for a paper

Plotly figures are made for exploring. For a static figure in a paper, take the numbers from
PyCauset and draw them with the plotting library you use:

- [`c.coordinates()`](../docs/classes/spacetime/pycauset.CausalSet.md#coordinates): an array of
  shape (n, d), time first.
- [`c.links()`](../docs/classes/spacetime/pycauset.CausalSet.md#links): a bool matrix, `L[i, j]`
  true when `i` precedes `j` with nothing in between.
- [`c.longest_chain()`](../docs/classes/spacetime/pycauset.CausalSet.md#longest_chain): an array
  of the element indices of a longest chain.

For example, with matplotlib, the links of a sprinkle with a longest chain in orange
(matplotlib is not installed with PyCauset):

```py
import numpy as np
from matplotlib.figure import Figure

import pycauset as pc

c = pc.spacetime.MinkowskiDiamond(2).sprinkle(120, seed=4)
t, x = c.coordinates().T
fig = Figure(figsize=(4, 4))
ax = fig.subplots()
for i, j in np.argwhere(np.asarray(c.links())):
    ax.plot([x[i], x[j]], [t[i], t[j]], color="0.75", lw=0.6)
chain = c.longest_chain()
ax.plot(x[chain], t[chain], color="tab:orange", lw=2)
ax.scatter(x, t, s=10, color="k")
ax.set_xlabel("x")
ax.set_ylabel("t")
fig.savefig("hasse.png", dpi=150)
```

![A Hasse diagram drawn with matplotlib, a longest chain in orange](../docs/assets/gallery/paper_hasse.png)

## See also

- [[docs/pycauset.vis/index.md|pycauset.vis]]: every plotter's keyword arguments
- [[docs/functions/pycauset.plot.md|pycauset.plot]], [[docs/functions/pycauset.show.md|pycauset.show]]
- [[docs/functions/pycauset.set_bool_print.md|pycauset.set_bool_print]]
- [[guides/Causal Sets|Causal Sets]]: sprinkling and coordinates
- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]: links, chains and layers
- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]: the outline and axis names a plot uses
