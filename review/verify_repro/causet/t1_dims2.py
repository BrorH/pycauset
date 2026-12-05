import pycauset as pc, time, sys, numpy as np
for d in [2.0, 2.5, '3', True, np.int64(3), 10, 12, 14, 16]:
    try:
        st = pc.spacetime.MinkowskiDiamond(d)
        t = time.time(); c = pc.causet(n=1000, spacetime=st, seed=1); el = time.time() - t
        print('dim', repr(d), '->', st, 'volume', st.volume(), f'n=1000 sprinkle {el:.2f}s', 'frac', c.relation_fraction(), 'coords', c.coordinates().shape)
    except Exception as e: print('dim', repr(d), 'raises', type(e).__name__, str(e)[:300])
st = pc.spacetime.MinkowskiDiamond(3)
for u, v in [((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (1, 1, 0)), ((0.5, 0, 0), (0.5, 0, 0)), ((1, 0, 0), (0, 0, 0)), ((0, 0), (1, 0)), ((0, 0, 0, 0), (1, 0, 0, 5)), ('ab', 'cd'), ((float('nan'), 0, 0), (1, 0, 0)), ((0,0,0),(5,0,0))]:
    try: print('is_causal', u, v, st.is_causal(u, v))
    except Exception as e: print('is_causal', u, v, 'raises', type(e).__name__, e)
print(type(st.boundary()), st.display_axes(), st == pc.spacetime.MinkowskiDiamond(3), repr(st))
print(pc.spacetime.MinkowskiDiamond(5).boundary(), pc.spacetime.MinkowskiDiamond(5).display_axes())
