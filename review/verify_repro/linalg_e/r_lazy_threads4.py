import sys; sys.path.insert(0, '.')
from lib import *
n = 257
rng = np.random.default_rng(5)
p, _, _ = build(rng, "dense", n, "float64")
q, _, _ = build(rng, "dense", n, "float64")
def chk(tag):
    r = {}
    for t in (1, 2, 4):
        pc.set_num_threads(t); r[t] = pc.sum(p @ q)
    print(tag, "same" if len(set(r.values())) == 1 else r)
chk("start")
for nm, f in [("trace", lambda: pc.trace(p)), ("norm", lambda: pc.norm(p)), ("normT", lambda: pc.norm(p.T)), ("sum0", lambda: p.sum(axis=0)), ("sum1", lambda: p.sum(axis=1)), ("mean", lambda: p.mean()),
              ("norm1", lambda: pc.norm(p, 1)), ("norminf", lambda: pc.norm(p, np.inf)), ("win", lambda: p[1:n-1, 1:n-1].sum()), ("s", lambda: (2.5*p).sum())]:
    for t in (1, 2, 4):
        pc.set_num_threads(t); f()
    chk("after " + nm)
