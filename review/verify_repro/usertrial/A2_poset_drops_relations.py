import pycauset as pc
import numpy as np
from pycauset import synthetic
c = synthetic.poset([(2, 1), (1, 0)])          # the chain 2 < 1 < 0
print("poset([(2,1),(1,0)]): n =", c.n, " relations =", int(c.C.sum()), " expected 3 (2<1, 1<0, 2<0)")
print(np.asarray(c.C).astype(int))
c = synthetic.poset([(0, 1), (1, 0)])          # a cycle: not a partial order
print("poset([(0,1),(1,0)]) (a cycle) -> accepted, relations:", np.asarray(c.C).astype(int).tolist(), "; validate():", c.validate())
c = synthetic.poset([(0, 5)], n=3)             # element 5 does not exist
print("poset([(0,5)], n=3) -> n =", c.n, "relations =", int(c.C.sum()))
c = synthetic.poset([(0, 0)]); print("poset([(0,0)]) (reflexive) -> relations", int(c.C.sum()))
