import os, sys, numpy as np, pycauset as pc
pc.set_num_threads(2)
M = pc.matrix(np.eye(2))
try:
    pc.save_npy(M, True)            # numpy.save(True, a): TypeError, nothing written
except TypeError as e:
    sys.stderr.write("TypeError: %s\n" % str(e)[:60])
try:
    os.fstat(1); sys.stderr.write("stdout still open\n")
except OSError as e:
    sys.stderr.write("stdout (fd 1) is now CLOSED: %s\n" % e)
