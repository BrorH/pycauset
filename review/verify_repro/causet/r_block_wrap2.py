import pycauset as pc, numpy as np, warnings
warnings.simplefilter('ignore')
from pycauset import synthetic as sy
C = sy.chain(100).C; BC = pc.matrix(((C,),)); Ao = np.asarray(C).astype(np.int64).astype(object)
X = BC; Xr = Ao
for p in range(2, 14):
    Xr = Xr @ Ao; mx = max(int(v) for v in Xr.ravel())
    try:
        X = X @ BC; g = np.asarray(X); ok = all(int(a) == int(b) for a, b in zip(g.ravel().tolist(), Xr.ravel().tolist()))
        el = X[0, 99]
        print(f'block chain(100)^{p}: exact max {mx} (2^{np.log2(float(mx)):.1f}); BlockMatrix dtype {X.dtype}, export dtype {g.dtype}, export exact={ok}, export max {g.max()}, element X[0,99]={el} exact {Xr[0,99]}')
    except Exception as e: print(f'block chain(100)^{p}: exact max 2^{np.log2(float(mx)):.1f} RAISES {type(e).__name__}: {str(e)[:150]}'); break
# mixed dtype grid
a8 = pc.matrix(np.full((2, 2), 100, np.int8)); f = pc.matrix(np.full((2, 2), 0.5)); 
G = pc.matrix(((a8, a8), (a8, a8))); print('int8 grid: G+G export', np.asarray(G + G)[0].tolist(), '| element', (G + G)[0, 0], '| G*G', np.asarray(G * G)[0].tolist(), '| G@G', np.asarray(G @ G)[0].tolist(), 'element', (G @ G)[0, 0])
u = pc.matrix(np.full((2, 2), 200, np.uint8)); U = pc.matrix(((u,),)); print('uint8 grid: U+U', np.asarray(U + U).tolist(), 'element', (U + U)[0, 0], '| U-U-U', np.asarray(U - U - U).tolist(), '| -U', np.asarray(-U).tolist(), 'dense -u', np.asarray(-u).tolist())
i32 = pc.matrix(np.full((2, 2), 2**30, np.int32)); I = pc.matrix(((i32,),)); print('int32 grid: I+I+I', np.asarray(I + I + I).tolist(), 'element', (I + I + I)[0, 0], '| I*I', np.asarray(I * I).tolist(), 'element', (I * I)[0, 0])
f32 = pc.matrix(np.full((2, 2), 3e38, np.float32)); F = pc.matrix(((f32,),)); print('float32 grid: F+F', np.asarray(F + F).tolist(), 'dense', np.asarray(f32 + f32).tolist())
