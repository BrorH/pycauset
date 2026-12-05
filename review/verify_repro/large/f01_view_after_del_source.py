# A disk-backed vector, a slice view of it, then `del` the source: is the backing file deleted while
# the view is alive (Storage and Memory: "deleted when the last object using it goes (a matrix and
# its views share one)"), and does the view still read the right values?
import sys, os, gc, numpy as np
import pycauset as pc
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tmp", "bk_lt")
pc.set_backing_dir(d)
for dt, n in (("uint64", 1793), ("float64", 2_000_001), ("int16", 1049), ("bool", 2500)):
    a = (np.arange(n) % 7 == 1) if dt == "bool" else (np.arange(n) % 1000).astype(dt)
    P = pc.vector(a, storage="disk")
    bf = P.get_backing_file()
    V = P[1:]
    print(dt, n, "view backing:", os.path.basename(str(V.get_backing_file())), "same file:", V.get_backing_file() == bf, end=" | ")
    del P; gc.collect()
    print("file exists after del source:", os.path.exists(bf), end=" | ")
    g = np.asarray(V)
    print("view values right:", np.array_equal(g, a[1:]), end=" | ")
    M = pc.matrix(np.arange(600 * 700).reshape(600, 700).astype(dt) if dt != "bool" else (np.arange(600 * 700).reshape(600, 700) % 3 == 0), storage="disk")
    bfm = M.get_backing_file(); T = M.T; del M; gc.collect()
    print("matrix .T: file exists after del:", os.path.exists(bfm))
    del V, T; gc.collect()
