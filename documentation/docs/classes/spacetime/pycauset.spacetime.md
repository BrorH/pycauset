# pycauset.spacetime

Regions of spacetime to sprinkle causal sets into.

*   [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]: the
    causal diamond in $d$-dimensional Minkowski space.
*   [[docs/classes/spacetime/pycauset.spacetime.KOrder.md|KOrder]]: the unit cube under the
    dominance order; its sprinkles are random $k$-orders.

Other spacetimes (cylinders, boxes, de Sitter, FLRW,
Schwarzschild, custom spacetimes) are planned for later releases. The causal sets sprinkled into
it are [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]] objects.

## Example

```python
import pycauset as pc

st = pc.spacetime.MinkowskiDiamond(2)
print(st, st.dimension())                      # MinkowskiDiamond(dimension=2) 2
c = pc.causet(n=500, spacetime=st, seed=42)
print(repr(c))                                 # <CausalSet n=500 spacetime=MinkowskiDiamond(dimension=2) seed=42>
print(c.coordinates().shape)                   # (500, 2): (t, x) for every element
```

## See also

* [[docs/classes/spacetime/pycauset.spacetime.MinkowskiDiamond.md|MinkowskiDiamond]]
* [[docs/functions/pycauset.causet.md|pycauset.causet]]: sprinkle into a spacetime
* [[docs/functions/pycauset.synthetic.md|pycauset.synthetic]]: orders without a spacetime
* [[guides/Causal Sets.md|Causal Sets guide]]
