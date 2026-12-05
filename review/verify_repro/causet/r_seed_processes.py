import pycauset as pc, numpy as np, hashlib, sys
from pycauset import synthetic as sy
out = []
for sd in ['abc', '', 'simulation_A_run_1', 7, 1.5, b'ab']:
    c = pc.causet(n=200, spacetime=pc.spacetime.MinkowskiDiamond(3), seed=sd)
    out.append(f'{sd!r}:{c.seed}:{hashlib.md5(np.packbits(np.asarray(c.C)).tobytes()).hexdigest()[:8]}')
c = pc.causet(density=300.0, seed='dens'); out.append(f'density:{c.n}:{c.seed}')
out.append('perc:' + hashlib.md5(np.packbits(np.asarray(sy.transitive_percolation(0.1, 100, seed=5).C)).tobytes()).hexdigest()[:8])
out.append('cm:' + hashlib.md5(np.packbits(np.asarray(pc.causal_matrix(100, seed=5))).tobytes()).hexdigest()[:8])
print(' '.join(out))
