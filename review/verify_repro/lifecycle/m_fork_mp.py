import multiprocessing as mp, numpy as np, pycauset as pc
def child(M): M[0, 0] = 99.0
if __name__ == "__main__":
    pc.set_num_threads(2)
    big = pc.matrix(np.zeros((3000, 3000)))      # 72 MB, below the 1 GiB threshold: RAM
    pc.set_memory_threshold(50 * 2**20)
    big2 = pc.matrix(np.zeros((3000, 3000)))     # above 50 MiB: file-backed
    for M in (big, big2):
        p = mp.get_context("fork").Process(target=child, args=(M,)); p.start(); p.join()
        print(M.backing_file[:40], "-> parent sees", M[0, 0])
