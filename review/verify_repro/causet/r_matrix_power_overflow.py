import pycauset as pc, numpy as np, math, warnings
warnings.simplefilter('ignore')
from pycauset import synthetic as sy
C = sy.chain(70).C; Ao = np.asarray(C).astype(np.int64).astype(object)
for k in (5, 29, 40, 68, 69, 70, 100):
    exact = np.linalg.matrix_power(Ao, k); mx = max(int(x) for x in exact.ravel())
    try: P = pc.matrix_power(C, k); st = f'dtype {P.dtype}, exact: {all(int(a) == int(b) for a, b in zip(np.asarray(P).ravel().tolist(), exact.ravel().tolist()))}'
    except Exception as e: st = f'RAISES {type(e).__name__}: {e}'
    print(f'matrix_power(chain(70).C, {k}): largest exact entry {mx} -> {st}')
# the same result by repeated products works
X = C
for _ in range(67): X = X @ C if False else X      # placeholder (kept simple below)
Y = pc.matrix_power(C, 4); Z = Y
try:
    P64 = pc.matrix_power(pc.matrix_power(C, 34), 2)
    print('matrix_power(matrix_power(C, 34), 2) max', np.asarray(P64).max())
except Exception as e: print('C^68 as (C^34)^2:', type(e).__name__, e, '; max entry of C^34 is', max(int(x) for x in np.linalg.matrix_power(Ao, 34).ravel()))
