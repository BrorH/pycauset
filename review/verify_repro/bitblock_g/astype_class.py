import sys; sys.path.insert(0, "/tmp/claude-0/s/420303154837/scratchpad/testG")
from plib import *
import collections
rng = np.random.default_rng(5)
res = collections.defaultdict(list)
for cls in ["tri", "tridiag", "sym", "anti", "diag", "herm", "skewherm"]:
    for dt in ALLDT:
        if not supported(cls, dt): continue
        o0, _ = make(cls, dt, 4, rng, special=False)
        for v in ["plain", "T", "x3", "xm1", "x2.5", "conj", "window"]:
            try: o = view(o0, v)
            except Exception: continue
            if type(o).__name__ != type(o0).__name__: continue
            for tgt in ALLDT:
                try: r = o.astype(tgt)
                except Exception as e:
                    res[(type(o).__name__, "raise " + type(e).__name__)].append((dt, v, tgt)); continue
                rc = type(r).__name__
                keep = rc == type(o).__name__
                srck = "b" if str(o.dtype) == "bool" else str(o.dtype)[0]
                tk = "b" if tgt == "bool" else tgt[0]
                if not keep:
                    res[(type(o).__name__, rc, srck + "->" + tk)].append((str(o.dtype), v, tgt))
for k, l in sorted(res.items()):
    vs = sorted(set(x[1] for x in l))
    print(len(l), k, "views", vs, "e.g.", l[:3])
