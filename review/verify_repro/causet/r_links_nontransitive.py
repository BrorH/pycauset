import pycauset as pc, numpy as np, warnings
warnings.simplefilter('ignore')
M = np.array([[0, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]], bool)    # 1 -> 2 -> 3 but no 1 -> 3
c = pc.CausalSet(matrix=pc.causal_matrix(M), validate=False); C = c.C
print('links()            :', np.asarray(c.links()).astype(int).tolist())
print('C & ~(C @ C > 0)   :', np.asarray(C & ~(C @ C > 0)).astype(int).tolist(), ' (the formula on the class page: 0 -> 3 is not a link, 0 -> 2 -> 3 exists)')
