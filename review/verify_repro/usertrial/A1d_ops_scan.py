import os, sys, warnings
import pycauset as pc
import numpy as np
warnings.simplefilter("ignore")
T = pc.get_num_threads()
def imp(a):
    pc.set_num_threads(1); A = pc.matrix(a); pc.set_num_threads(T); return A
def last_ok(P, expect): 
    pc.set_num_threads(1); o = np.asarray(P); pc.set_num_threads(T); return int((o != expect).sum())
ops = {"import": None, "A+A": lambda A: A + A, "A*A": lambda A: A * A, "A+1": lambda A: A + 1, "A>0": lambda A: A > 0, "copy": lambda A: A.copy(), "astype f4": lambda A: A.astype("float32"), "A/3": lambda A: A / 3, "-A (mat.)": lambda A: pc.materialize(-A), "A.T+A": lambda A: A.T + A, "A@A": lambda A: A @ A}
refs = {"A+A": lambda a: a + a, "A*A": lambda a: a * a, "A+1": lambda a: a + 1, "A>0": lambda a: a > 0, "copy": lambda a: a, "astype f4": lambda a: a.astype(np.float32), "A/3": lambda a: a / 3, "-A (mat.)": lambda a: -a, "A.T+A": lambda a: a.T + a, "A@A": lambda a: a @ a}
for n in (1546, 1547, 1999, 2000, 2012, 2500):
    a = np.full((n, n), 2.0); A = imp(a); res = {}
    pc.set_num_threads(T); B = pc.matrix(a); res["import"] = last_ok(B, a)
    for k, f in ops.items():
        if f is None: continue
        R = f(A)
        if k == "A@A": res[k] = "ok" if np.allclose(np.asarray(R), refs[k](a)) else "WRONG"; continue
        res[k] = last_ok(R, refs[k](a))
    print(n, res); sys.stdout.flush()
# vectors and rectangular with the same element count
for shape in ((1547*1547,), (1, 1547*1547), (1547*1547, 1), (7, 341887), (1999*1999,), (4000000,), (2393209 + 1,)):
    a = np.full(shape, 2.0)
    pc.set_num_threads(T)
    B = pc.vector(a) if len(shape) == 1 else pc.matrix(a)
    pc.set_num_threads(1); o = np.asarray(B); pc.set_num_threads(T)
    R = np.asarray((B + B)); 
    print(shape, "import wrong:", int((o != a).sum()), " B+B wrong:", int((R != 2*o).sum()))
# other dtypes import at n=1547
for dt in (np.float32, np.int8, np.int16, np.int32, np.int64, np.uint8, np.complex64, np.complex128, np.bool_):
    a = np.ones((1547, 1547), dtype=dt); print(np.dtype(dt), "import wrong:", int((np.asarray(pc.matrix(a)) != a).sum()), end=" | ")
    a = np.ones((2000, 2000), dtype=dt); print("n=2000 [1:,1:] export wrong:", int((np.asarray(pc.matrix(a)[1:, 1:]) != 1).sum()))
