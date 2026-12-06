import sys; sys.path.insert(0, '.')
from lib import *
n = 257
rng = np.random.default_rng(5)
p, _, _ = build(rng, "dense", n, "float64")
q, _, _ = build(rng, "dense", n, "float64")
for k in range(3):
    r = {}
    for t in (1, 2, 4):
        pc.set_num_threads(t); r[t] = pc.sum(p @ q)
    print("sum(p@q)", r)
pc.set_num_threads(2)
print(p.sum())
for k in range(2):
    r = {}
    for t in (1, 2, 4):
        pc.set_num_threads(t); r[t] = pc.sum(p @ q)
    print("after p.sum(): sum(p@q)", r)
