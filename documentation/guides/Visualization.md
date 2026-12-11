# Visualization

To look at a causal set, draw it. PyCauset makes [Plotly](https://plotly.com/python/) figures,
interactive in a notebook or a browser, which you can save as a web page or change with any
Plotly method. The first one puts each element at its spacetime coordinates:

```pycon
>>> import pycauset as pc
>>> c = pc.causet(3000, seed=42)
>>> fig = c.plot_embedding()
```

`fig.show()` displays it (below the cell in a notebook, in a browser tab from a script), and
[`pc.show(c)`](../docs/functions/pycauset.show.md) draws and displays in one call.
`fig.write_html("diamond.html")` saves a self-contained page that opens anywhere.

There are three pictures of a causal set, and every plotter is also a method of the causal set,
as `c.plot_embedding()` above:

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

A set built from a matrix has no coordinates, so `plot_embedding` raises `ValueError` for it;
draw it with [`plot_hasse`](../docs/functions/pycauset.plot_hasse.md) instead.

`show_relations=True` adds a faint line for every related pair among the plotted points (the
whole relation, not only the links):

```pycon
>>> small = pc.causet(150, seed=7)
>>> fig = small.plot_embedding(show_relations=True)
```

A 3D diamond is drawn in three dimensions, with its rim and tips. A 4D one has no
three-dimensional picture: the plot shows the first three axes ($t, x, y$) and warns that it
dropped $z$. The argument `spacetime=` of [`pc.causet`](../docs/functions/pycauset.causet.md)
chooses the region sprinkled into, here a four-dimensional
[`MinkowskiDiamond`](../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md) (the
default is the 2D one):

```pycon
>>> c4 = pc.causet(500, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
>>> fig = c4.plot_embedding()
```

![A 4D diamond, first three axes](../docs/assets/gallery/diamond_4d_embedding.png)

## The Hasse diagram

[`plot_hasse`](../docs/functions/pycauset.plot_hasse.md) draws only the links, the relations
with nothing in between, so the skeleton of the order shows instead of a solid mass of lines.
[`pc.plot(c)`](../docs/functions/pycauset.plot.md) draws the same, and is the quickest look at
any causal set:

```pycon
>>> fig = pc.plot(pc.causet(80, seed=7))
```

![Hasse diagram of an 80-element sprinkle](../docs/assets/gallery/diamond_hasse.png)

A set without coordinates (built from a matrix, or from
[`pc.synthetic`](../docs/functions/pycauset.synthetic.md), such as a product order, the grid
`pc.synthetic.product_order((4, 4))`) is drawn in layers: each element at the height of the
longest chain ending at it, the elements of a layer side by side.

```pycon
>>> fig = pc.plot(pc.synthetic.product_order((4, 4)))
```

## The causal matrix

[`plot_causal_matrix`](../docs/functions/pycauset.plot_causal_matrix.md) draws `C` as a
heatmap, a bright cell where the row's element precedes the column's. With the elements in time
order the matrix is strictly upper triangular, and the texture of the triangle shows the
geometry: in 2D about half of it is filled, in 4D about a tenth.

```pycon
>>> fig = pc.causet(120, seed=7).plot_causal_matrix()
```

![Causal matrix heatmap](../docs/assets/gallery/causal_matrix.png)

One option you may want: `color_scale`, any Plotly colour scale, such as `"Greys"`.

### In the terminal

[`pc.set_bool_print`](../docs/functions/pycauset.set_bool_print.md) prints a bool matrix or
vector as text. Its options:

- `"digits"`: the default, 0 and 1.
- `"blocks"`: a grid, a filled cell for 1 and a dot for 0, the heatmap as text. It needs a
  terminal that shows Unicode; otherwise `set_bool_print` raises `ValueError`.
- `one=` and `zero=`: your own cells, for example `pc.set_bool_print(one="#", zero=".")`, plain
  ASCII. Given alone they turn the grid on too.

The setting stays until you change it, and the call returns the previous one.

```pycon
>>> previous = pc.set_bool_print("blocks")
>>> print(pc.causet(12, seed=1).C)
· · ████· ██████████████
· · · ██· · ██· ████████
· · · · · · ██· ████████
· · · · · · ██· ████████
· · · · · ██· ██· ██████
· · · · · · · ██· ██████
· · · · · · · · · ██████
· · · · · · · · · · ████
· · · · · · · · · · · ██
· · · · · · · · · · ████
· · · · · · · · · · · ██
· · · · · · · · · · · ·
>>> previous = pc.set_bool_print("digits")
```

A large matrix is summarised as NumPy summarises it, with its edge rows and columns.

## Large sets

A browser cannot draw millions of points, so each plotter caps what it draws. Above the cap it
draws a seeded random subset, the same one every time for the same set, and emits a
[`PyCausetPerformanceWarning`](../docs/classes/core/pycauset.PyCausetWarning.md) naming what it
sampled. The caps:

| function | drawn in full up to |
|---|---|
| `plot_embedding` | 50,000 elements (and 20,000 related pairs with `show_relations=True`, a random subset above) |
| `plot_hasse` | 500 elements |
| `plot_causal_matrix` | 2,000 rows |

For a Hasse diagram of a sample, the lines are the links of that sub-order (two sampled elements
with no sampled element between them), not links of the whole set; the figure's title says so.
For a large causal matrix only the sampled sub-matrix is drawn, so a large file-backed set stays
cheap.

Two keyword arguments change this:

- `max_points=`: another cap.
- `force=True`: draw everything. Use it when you know the figure is affordable.

```pycon
>>> big = pc.causet(5000, seed=12345)
>>> fig = big.plot_hasse(max_points=200)
>>> fig = small.plot_embedding(force=True)
```

## Figures for a paper

Plotly figures are made for exploring. For a static figure in a paper, take the numbers from
PyCauset and draw them with the plotting library you use:

- [`c.coordinates()`](../docs/classes/spacetime/pycauset.CausalSet.md#coordinates): an array of
  shape (n, d), time first.
- [`c.links()`](../docs/classes/spacetime/pycauset.CausalSet.md#links): a bool matrix, `L[i, j]`
  true when `j` covers `i`.
- [`c.longest_chain()`](../docs/classes/spacetime/pycauset.CausalSet.md#longest_chain): an array
  of the element indices of a longest chain.

For example, with matplotlib:

```python
import numpy as np
from matplotlib.figure import Figure

c = pc.causet(120, seed=4)
t, x = c.coordinates().T
fig = Figure(figsize=(4, 4))
ax = fig.subplots()
for i, j in np.argwhere(np.asarray(c.links())):
    ax.plot([x[i], x[j]], [t[i], t[j]], color="0.75", lw=0.6)
chain = c.longest_chain()
ax.plot(x[chain], t[chain], color="tab:orange", lw=2)
ax.scatter(x, t, s=10, color="k")
fig.savefig("hasse.png", dpi=150)
```

## Your own spacetime

The outline and the axis names of a plot come from the spacetime. A new spacetime class
provides `boundary()` (the diamond in 2D, its rim circle and tip-to-tip lines in 3D, nothing
above) and `display_axes()` (`t`, `x`, `y`, `z`), as
[`MinkowskiDiamond`](../docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md) does.

## See also

- [[docs/pycauset.vis/index.md|pycauset.vis]]: every plotter's keyword arguments
- [[docs/functions/pycauset.plot.md|pycauset.plot]], [[docs/functions/pycauset.show.md|pycauset.show]]
- [[docs/functions/pycauset.set_bool_print.md|pycauset.set_bool_print]]
- [[guides/Causal Sets|Causal Sets]]: sprinkling and coordinates
- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]: links, chains and layers
- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]: `boundary()` and `display_axes()`
