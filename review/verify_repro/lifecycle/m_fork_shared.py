import os, numpy as np, pycauset as pc
pc.set_num_threads(2)
pc.set_memory_threshold(1)                 # every new object goes to a file (as any large one does)
D = pc.matrix(np.zeros((2, 2)))
R = np.zeros((2, 2))
pid = os.fork()
if pid == 0:                               # child: write, then leave without cleanup
    D[0, 0] = 99.0; R[0, 0] = 99.0
    os._exit(0)
os.waitpid(pid, 0)
print("parent sees D[0,0] =", D[0, 0], "| numpy array:", R[0, 0], "| backing:", D.backing_file)
