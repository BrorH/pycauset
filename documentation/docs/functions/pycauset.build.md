---
search:
  boost: 10
---
<!-- Generated from the docstring by tools/gen_api_docs.py: edit the docstring, not this page. -->
# pycauset.build

```python
pycauset.build(c=None, *, open_browser=True)
```

Draw a small causal set in the browser, and get it back as a `CausalSet`.

Opens the causal set builder: a page where you place points and draw relations (or let the
light cones of 2D Minkowski space decide them), with the Hasse diagram, the causal matrix,
links, a longest chain, layers, pasts, futures and intervals, and the matrix to copy. "Send
to Python" returns the set here; "Cancel" returns None. "Save matrix" and "Save causal set"
download `.pycauset` files of it (as `pycauset.save` of `c.C`, or of the set, writes them),
without ending the session. The same page is on the documentation site, without the Python
session.

## Parameters

* **c** (*CausalSet or None*): A set to start from (at most 500 elements): a sprinkle into the 2D `MinkowskiDiamond` is drawn at its points with the light cones, any other as its Hasse diagram in layers; labels it has (`c.labels`) are kept, and names (a poset string's) are shown on the points. None starts with the last set drawn in this browser (or an example).
* **open_browser** (*bool*): Open the page: in a browser tab, or inline in a Jupyter notebook. False only prints its address (to open it yourself, for example on another machine through a tunnel).

## Returns

* **CausalSet or None**: The set sent from the page: drawn relations give a set built from its causal matrix (natural labelling: the page numbers the elements upwards), light cones a set of stored points in `MinkowskiDiamond(2)`, the order computed by the engine. Labels kept on the page, or the points' names, come back as `c.labels`. `c.drawn` is "Drawn with pc.build()" (saved with the set; `c.drawn = None` removes it), unless the set sent back is the one given, unchanged: it then keeps that set's note. None when cancelled.

## Notes

The call waits until the page sends or cancels (Ctrl-C stops waiting). The page is served
by a small HTTP server on 127.0.0.1 only, on a free port, for this call; a random token
ties the page to the call.

## Examples

```python
import pycauset as pc

# c = pc.build()                       # draw from scratch
# c = pc.build(pc.spacetime.MinkowskiDiamond(2).sprinkle(20, seed=1))   # start from a sprinkle
```

## See also

* [[docs/functions/pycauset.causet.md|pycauset.causet]]: a causal set from a causal matrix
* [[docs/functions/pycauset.plot_hasse.md|pycauset.plot_hasse]]: a set's Hasse diagram (Plotly)
* [[guides/Causal Sets.md|Causal Sets]]
