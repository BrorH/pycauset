import warnings; warnings.simplefilter("ignore")
import pycauset as pc
import numpy as np
def show(label, f):
    try:
        r = f()
        if isinstance(r, (pc.MatrixBase, pc.VectorBase)):
            r = "%s dtype=%s %s" % (type(r).__name__, r.dtype, np.asarray(r).tolist())
        elif isinstance(r, np.ndarray):
            r = "ndarray dtype=%s %s" % (r.dtype, r.tolist())
        print("%-58s -> %s" % (label, r))
    except BaseException as e:
        print("%-58s -> RAISES %s: %s" % (label, type(e).__name__, str(e)[:160]))
