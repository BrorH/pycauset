import warnings; warnings.simplefilter("ignore")
import pycauset as pc, numpy as np, os, glob, shutil, sys, subprocess, json, collections
W = "/tmp/claude-0/s/420303154837/scratchpad/testG/bmc"
rng = np.random.default_rng(int(sys.argv[1]))
if sys.argv[2] == "build":
    shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    A = pc.matrix(rng.standard_normal((3, 4))); B = pc.causal_matrix(np.triu(rng.random((3, 3)) < .5, 1))
    D = pc.matrix(rng.integers(-5, 5, (5, 4)).astype(np.int16)); E = pc.identity(5, dtype="float32") * 2.5
    BM = pc.matrix(((A, B), (D, E[:, :3] if False else pc.matrix(rng.standard_normal((5, 3)))))) * 1.0
    pc.save(BM, f"{W}/bm.pycauset"); np.save(f"{W}/ref.npy", np.asarray(pc.load(f"{W}/bm.pycauset")))
    files = [f"{W}/bm.pycauset"] + sorted(glob.glob(f"{W}/bm.pycauset.blocks.*/*"))
    jobs = []
    for f in files:
        data = open(f, "rb").read(); L = len(data)
        for k in range(60):
            kind = rng.choice(["trunc", "flip", "flip"])
            if kind == "trunc":
                pos = int(rng.integers(0, L)); nd = data[:pos]
            else:
                pos = int(rng.integers(0, L)); b = bytearray(data); b[pos] ^= int(rng.integers(1, 256)); nd = bytes(b)
            jobs.append((f, str(kind), pos, L, nd.hex()))
    json.dump(jobs, open(f"{W}/jobs.json", "w"))
    print(len(jobs), "jobs; children:", [os.path.basename(x) for x in files])
else:
    jobs = json.load(open(f"{W}/jobs.json")); start = int(sys.argv[3]); ref = np.load(f"{W}/ref.npy")
    for i in range(start, len(jobs)):
        f, kind, pos, L, h = jobs[i]
        orig = open(f, "rb").read()
        open(f, "wb").write(bytes.fromhex(h))
        print("START", i, flush=True)
        try:
            X = pc.load(f"{W}/bm.pycauset", verify=bool(i % 3))
            e = np.asarray(X)
            print("RES", i, "same" if np.array_equal(e, ref, equal_nan=True) and e.dtype == ref.dtype else "DIFF", os.path.basename(f), kind, pos, L, i % 3 != 0, flush=True)
        except Exception as ex:
            print("RES", i, "raise", os.path.basename(f)[:20], kind, type(ex).__name__, str(ex)[:80].replace(" ", "_"), flush=True)
        finally:
            open(f, "wb").write(orig)
    print("DONE")
