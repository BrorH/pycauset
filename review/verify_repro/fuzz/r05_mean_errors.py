from _h import *
big = np.full((2, 2), 2**62, dtype=np.int64)
show("int64 mean()            (numpy %r)" % big.mean(), lambda: pc.matrix(big).mean())
show("int64 mean(axis=0)      (numpy %r)" % big.mean(axis=0).tolist(), lambda: pc.matrix(big).mean(axis=0))
show("np.mean(pc int64, axis=1)", lambda: np.mean(pc.matrix(big), axis=1))
show("empty matrix mean()     (numpy nan)", lambda: pc.matrix(np.zeros((0, 0))).mean())
show("empty vector mean()     (numpy nan)", lambda: pc.vector(np.zeros(0)).mean())
show("(0,3) mean(axis=0)      (numpy [nan, nan, nan])", lambda: pc.matrix(np.zeros((0, 3))).mean(axis=0))
