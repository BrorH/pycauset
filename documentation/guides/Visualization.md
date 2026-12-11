# Visualization

A causal set has three natural pictures: its elements at their spacetime coordinates (the
embedding), its links (the Hasse diagram), and its causal matrix. PyCauset draws each with
Plotly, which is installed with it, and returns an ordinary Plotly `Figure`: interactive in a
notebook or browser, saved to HTML with one call, and changed with any Plotly method.

```python
import os
import tempfile
import warnings

import pycauset as pc

c = pc.causet(n=3000, seed=42)

fig = pc.plot_embedding(c)     # top-level function: a plotly Figure
fig = c.plot_embedding()       # the same, as a method
print(type(fig).__name__)      # Figure
```

To look at it: `fig.show()` opens it in the browser (in a notebook, below the cell), and
`pc.show(c)` does both steps in one call. To keep it: `fig.write_html(path)` writes a
standalone page that opens anywhere.

```python
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "diamond.html")
    fig.write_html(path)                     # a self-contained interactive page
    print(os.path.getsize(path) > 0)         # True
```

| function | what it draws | default cap (`max_points`) |
|---|---|---|
| [[docs/functions/pycauset.plot_embedding.md|plot_embedding]] | elements at their coordinates, coloured by time | 50,000 |
| [[docs/functions/pycauset.plot_hasse.md|plot_hasse]] (and [[docs/functions/pycauset.plot.md|plot]]) | the links, at the coordinates or in layers | 500 |
| [[docs/functions/pycauset.plot_causal_matrix.md|plot_causal_matrix]] | the causal matrix as a heatmap | 2,000 |
| [[docs/functions/pycauset.show.md|show]] | opens the embedding (or, without coordinates, the Hasse diagram) | |

Each is a top-level function and a method of `CausalSet`; the keyword arguments are in
[[docs/pycauset.vis/index.md|pycauset.vis]].

## The embedding

`plot_embedding` places each element at its coordinates, time up, and draws the outline of
the region. The coordinates are regenerated from the seed (they are not stored), so a set
built from a matrix has none, and `plot_embedding` raises `ValueError` for it.

![3000 elements in the 2D Minkowski diamond](../docs/assets/gallery/diamond_embedding.png)

*3000 points in the 2D diamond. Colour is the time coordinate; the white outline is the diamond.*

`show_relations=True` adds a faint line for every related pair among the plotted points (the
whole relation, not only the links). There are $O(n^2)$ such pairs, so above `max_relations`
(20,000) a seeded random subset is drawn, with a warning:

```python
small = pc.causet(n=150, seed=7)
fig = small.plot_embedding(show_relations=True, marker_size=5, title="150 events and their relations")
print(len(fig.data))           # 3 traces: relations, events, outline
```

A 3D diamond is drawn in three dimensions with its rim and tips. A 4D one has no
three-dimensional picture: the plot shows the first three axes ($t, x, y$) and warns that it
dropped $z$, rather than truncating silently.

```python
c4 = pc.causet(n=500, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=1)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fig = c4.plot_embedding()
print(caught[0].category.__name__)   # PyCausetWarning
```

![A 4D diamond, first three axes](../docs/assets/gallery/diamond_4d_embedding.png)

The spacetime decides its outline and axis names, not the plotter: `MinkowskiDiamond` gives
`boundary()` (the diamond in 2D, its rim circle and tip-to-tip lines in 3D, nothing above) and
`display_axes()` (`t`, `x`, `y`, `z`).

## The Hasse diagram

`plot_hasse` draws only the links, the relations with nothing in between, so the skeleton of
the order is visible instead of a solid mass of lines. `pc.plot(c)` is the same plot, the
quickest look at any causal set.

```python
fig = pc.plot(pc.causet(n=80, seed=7))        # at the spacetime coordinates
```

![Hasse diagram of an 80-element sprinkle](../docs/assets/gallery/diamond_hasse.png)

A set without coordinates (built from a matrix, or from `pc.synthetic`) is drawn in layers:
each element at the height of the longest chain ending at it, the elements of a layer side by
side.

```python
from pycauset import synthetic

fig = pc.plot(synthetic.product_order((4, 4)))     # a 4 x 4 grid, drawn by layer
```

![Hasse diagram of pc.causet(12, seed=1)](../docs/assets/gallery/causet12_hasse.png)

Above 500 elements the diagram is of a seeded random subset, and its lines are the links of
that sub-order (two sampled elements with no sampled element between them), not links of the
whole set. The title and the warning say so:

```python
big = pc.causet(n=5000, seed=12345)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fig = big.plot_hasse()
print(fig.layout.title.text)
# Hasse Diagram of a 500-element sub-order (subsample of 500 of 5000 points)
```

## The causal matrix

`plot_causal_matrix` draws `C` as a heatmap, a bright cell where the row element precedes the
column element. With time labels the matrix is strictly upper triangular, and the triangle's
texture shows the geometry: in 2D about half of the triangle is filled, in 4D about a tenth
of it.

```python
fig = small.plot_causal_matrix(color_scale="Greys")   # any Plotly colour scale; a two-tone default
```

![Causal matrix heatmap](../docs/assets/gallery/causal_matrix.png)

The selection of rows and columns for a large set happens in the engine, so only the plotted
sub-matrix is exported (at most 2,000 x 2,000 bytes by default), whatever n is.

### In the terminal

`pc.set_bool_print("blocks")` makes every bool matrix and vector print as a grid, a filled cell
for 1 and a dot for 0: the heatmap as text, in `print` and in an interactive session. It stays
on until you change it, and returns the previous setting so you can restore it:

```python
previous = pc.set_bool_print("blocks")
print(pc.causet(12, seed=1).C)
pc.set_bool_print(**previous)
```

```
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
```

`one=` and `zero=` choose your own cells (given alone, as in
`pc.set_bool_print(one="#", zero=".")`, they turn the grid on too); `"digits"` is the default.
A large matrix is summarised as NumPy summarises it, with its edge rows and columns. The block
characters need a terminal that shows Unicode; `one="#", zero="."` is plain ASCII. A console
that cannot show the cells (a Windows console in the cp1252 code page) makes `set_bool_print`
raise `ValueError`.

## Large sets

A browser cannot draw millions of points, so each plotter caps what it draws (the table at the
top). Above the cap it draws a seeded random subset, the same one every time for the same set,
and emits a `PyCausetPerformanceWarning` naming what it sampled. `max_points=...` sets another
cap, and `force=True` (or `max_points=None`) draws everything:

```python
fig = big.plot_hasse(max_points=200, title="200 of 5000")   # a smaller subset (warns)
fig = small.plot_embedding(force=True)                      # every point
```

## Figures for a paper

Plotly figures are made for exploring. For a static figure in a paper, take the numbers from
PyCauset and draw them with the plotting library you use: `c.coordinates()` gives the
positions (shape (n, d), time first), `c.links()` the lines, and the order methods the
highlighted sets. The figures in these guides are drawn that way with matplotlib (which
PyCauset does not install); for example:

```py
import numpy as np
import pycauset as pc
from matplotlib.figure import Figure

c = pc.causet(n=120, seed=4)
t, x = c.coordinates().T                       # time and space of every element
L = np.asarray(c.links())                      # the links as a NumPy bool array
fig = Figure(figsize=(4, 4))
ax = fig.subplots()
for i, j in np.argwhere(L):
    ax.plot([x[i], x[j]], [t[i], t[j]], color="0.75", lw=0.6)
ax.scatter(x, t, s=10, color="k")
chain = c.longest_chain()
ax.plot(x[chain], t[chain], color="tab:orange", lw=2)
fig.savefig("hasse.png", dpi=150)
```

The scripts in `tools/figures/` (for example `causet_anatomy.py`, the figure in
[[guides/Causal Sets|Causal Sets]]) are complete examples.

## See also

- [[docs/pycauset.vis/index.md|pycauset.vis]]: every plotter's keyword arguments
- [[docs/functions/pycauset.plot.md|pycauset.plot]], [[docs/functions/pycauset.show.md|pycauset.show]]
- [[docs/functions/pycauset.set_bool_print.md|pycauset.set_bool_print]]
- [[guides/Causal Sets|Causal Sets]]: sprinkling and coordinates
- [[guides/Analyzing a Causal Set|Analyzing a Causal Set]]: links, chains and layers
- [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]: `boundary()` and `display_axes()`
