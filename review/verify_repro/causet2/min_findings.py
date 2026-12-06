import numpy as np, pycauset as pc, warnings
warnings.simplefilter('ignore')
pc.set_num_threads(2)
def t(l,f):
    try: print(l,'->',f())
    except Exception as e: print(l,'->',type(e).__name__+':',str(e)[:160].replace('\n',' '))
print('== causal_matrix seed')
for s in [-1, 2**64, 1.0, 'run A', True]:
    t(repr(s), lambda: int(pc.sum(pc.causal_matrix(4, seed=s))))
print('== density numpy scalar')
for d in [np.float32(50.0), np.int64(50), np.float64(50.0)]:
    t(repr(d), lambda: pc.causet(density=d, seed=1))
print('== matrix + seed mismatch')
st=pc.spacetime.MinkowskiDiamond(2)
a=pc.causet(n=10, spacetime=st, seed=1)
b=pc.causet(matrix=a.C, spacetime=st, seed=2)
X=b.coordinates(); C=np.asarray(pc.to_numpy(b.C))
R=np.array([[st.is_causal(X[i],X[j]) for j in range(10)] for i in range(10)])
print('accepted:', b, ' order of coordinates == b.C:', (R==C).all(), ' mismatched pairs:', int((R!=C).sum()))
print('== is_causal lengths')
st3=pc.spacetime.MinkowskiDiamond(3)
t('3D, 2-vectors', lambda: st3.is_causal(np.array([0.,0.]), np.array([0.5,0.1])))
t('3D, 3- and 2-vector', lambda: st3.is_causal(np.array([0.,0.,0.]), np.array([0.5,0.1])))
t('3D, 1-vectors', lambda: st3.is_causal(np.array([0.]), np.array([1.])))
print('== mm dmin string')
c=pc.causet(n=100, seed=1)
t("dmin='1'", lambda: c.myrheim_meyer_dimension(dmin='1'))
t("dmax='9'", lambda: c.myrheim_meyer_dimension(dmax='9'))
t('nonsquare matrix=', lambda: pc.causet(matrix=pc.zeros((3,4),dtype='bool')))
print('== relation fraction n<2')
from pycauset import synthetic as syn
for n in (0,1,2):
    t(f'chain({n}).relation_fraction()', lambda: syn.chain(n).relation_fraction())
t('chain(1).myrheim_meyer_dimension()', lambda: syn.chain(1).myrheim_meyer_dimension())
print('== inv(I - C) signed zeros')
Z=pc.inv(pc.identity(2)-syn.antichain(2).C); print(np.asarray(pc.to_numpy(Z)).tolist(), 'numpy', np.linalg.inv(np.eye(2)).tolist())
for th in (1,2,1):
    pc.set_num_threads(th); c=pc.causet(n=200, spacetime=pc.spacetime.MinkowskiDiamond(4), seed=204)
    Z=np.asarray(pc.to_numpy(pc.inv(pc.identity(200)-c.C))); print('threads',th,'-0.0 entries', int((np.signbit(Z)&(Z==0)).sum()))
