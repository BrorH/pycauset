import os, sys, numpy as np, pycauset as pc
pc.set_num_threads(2)
pc.set_memory_threshold(1)
D = pc.matrix(np.ones((2, 2)))
f = D.backing_file
pid = os.fork()
if pid == 0:
    sys.exit(0)                            # child ends normally, touching nothing
os.waitpid(pid, 0)
print("parent's backing file still exists:", os.path.exists(f), f)
