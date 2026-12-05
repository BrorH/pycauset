import pycauset as pc, numpy as np, warnings
warnings.simplefilter('ignore')
C3 = pc.causal_matrix(np.triu(np.ones((3, 3)), 1))          # the 3-chain
for name, m in [('3 * C', 3 * C3), ('C + C', C3 + C3), ('dense float 0.5*chain', pc.matrix(np.triu(np.ones((3, 3)), 1) * 0.5)), ('dense float -chain', pc.matrix(-np.triu(np.ones((3, 3)), 1)))]:
    c = pc.CausalSet(matrix=m)            # validate=True (default) accepts it
    print(f'CausalSet(matrix={name}): C class {type(c.C).__name__} dtype {c.C.dtype}; relation_fraction() = {c.relation_fraction()} (a 3-chain: 1.0, and never outside [0, 1])')
    try: c.links()
    except Exception as e: print('   links():', type(e).__name__, e)
    try: print('   myrheim_meyer_dimension():', c.myrheim_meyer_dimension())
    except Exception as e: print('   myrheim_meyer_dimension():', type(e).__name__, e)
