import pycauset as pc
from pycauset import synthetic
c = pc.causet(n=1000, seed=1)                       # 2D sprinkle
print("default:", c.myrheim_meyer_dimension())
print("dmin=3 (true value outside the range):", c.myrheim_meyer_dimension(dmin=3.0))
print("dmin=5, dmax=2 (reversed):", c.myrheim_meyer_dimension(5, 2))
print("antichain(50):", synthetic.antichain(50).myrheim_meyer_dimension(), " n=1:", pc.causet(n=1, seed=1).myrheim_meyer_dimension(), " n=0:", pc.causet(n=0, seed=1).myrheim_meyer_dimension())
c11 = pc.causet(n=50, spacetime=pc.spacetime.MinkowskiDiamond(11), seed=1); print("11-D sprinkle of 50:", c11.relation_fraction(), c11.myrheim_meyer_dimension())
