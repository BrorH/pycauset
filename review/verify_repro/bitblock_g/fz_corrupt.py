"""corrupt / truncated files for load, load_npy, load_npz, convert_file, block matrices.
fz_corrupt.py SEED K"""
import sys, os, json, subprocess, collections, shutil, glob
sys.path.insert(0, "/tmp/claude-0/s/420303154837/scratchpad/testG")
W = "/tmp/claude-0/s/420303154837/scratchpad/testG/corrupt"
PP = "/tmp/claude-0/s/420303154837/scratchpad/snap4"


def build(seed):
    from plib import pc, np, make, view, exp
    shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    rng = np.random.default_rng(seed)
    origs = []
    specs = [("dense", "float16", 9, "plain"), ("dense", "uint64", 33, "T"), ("dense_bool", "bool", 65, "plain"),
             ("rect", "complex_float16", 4, "TxC"), ("causal", "bool", 129, "plain"), ("sym", "float32", 9, "x2.5"),
             ("tri", "uint16", 12, "T"), ("anti", "int16", 7, "plain"), ("herm", "complex_float32", 6, "plain"),
             ("diag", "float64", 10, "x-1j"), ("ident", "int64", 5, "plain"), ("vec", "complex_float64", 33, "plain"),
             ("vec", "bool", 130, "plain"), ("unitvec", "uint8", 9, "plain"), ("CC", "bool", 40, "plain"),
             ("CmCT", "bool", 20, "plain"), ("lazyprod", "float64", 30, "plain"), ("skewherm", "complex_float64", 5, "conj")]
    for i, (cls, dt, n, v) in enumerate(specs):
        b, a = make(cls, dt, n, rng); o = view(b, v)
        p = f"{W}/orig_{i}.pycauset"; pc.save(o, p)
        np.save(f"{W}/orig_{i}.npy", exp(o))
        origs.append((p, f"{cls} {dt} n={n} {v}", "pycauset"))
    c = pc.causet(n=100, seed=seed); p = f"{W}/orig_c.pycauset"; pc.save(c, p)
    np.save(f"{W}/orig_c.npy", exp(c.C)); origs.append((p, "causet n=100", "pycauset"))
    # npy / npz sources
    for j, (arr) in enumerate([np.arange(12.0).reshape(3, 4), (np.arange(70) % 3 == 0), np.arange(9, dtype=np.int16).reshape(3, 3)]):
        q = f"{W}/src_{j}.npy"; np.save(q, arr); np.save(f"{W}/src_{j}_ref.npy", arr)
        origs.append((q, f"npy {arr.dtype} {arr.shape}", "npy"))
        z = f"{W}/srcz_{j}.npz"; np.savez(z, a=arr, b=arr[:1]); np.save(f"{W}/srcz_{j}_ref.npy", arr)
        origs.append((z, f"npz {arr.dtype} {arr.shape}", "npz"))
    return origs


def corruptions(path, rng, k):
    data = open(path, "rb").read(); L = len(data)
    out = []
    cuts = {0, 1, 6, 7, 8, 10, 16, 64, 100, 128, 200, 4095, 4096, 4097, L - 1, L - 2, L - 8, L // 2}
    cuts |= set(int(x) for x in rng.integers(0, L, size=k))
    for c in sorted(cuts):
        if 0 <= c < L:
            out.append(("trunc", c, data[:c]))
    out.append(("append", L, data + b"\x00" * 100))
    out.append(("append", L, data + bytes(rng.integers(0, 256, 4096, dtype=np.uint8))))
    for _ in range(k):
        pos = int(rng.integers(0, L)); b = bytearray(data); b[pos] ^= int(rng.integers(1, 256)); out.append(("flip", pos, bytes(b)))
    for pos in list(range(0, min(L, 160))) + list(range(max(0, L - 400), L)):
        if rng.random() < 0.35:
            b = bytearray(data); b[pos] ^= 1 << int(rng.integers(0, 8)); out.append(("flip1", pos, bytes(b)))
    # random garbage of same length
    out.append(("garbage", L, bytes(rng.integers(0, 256, L, dtype=np.uint8))))
    return out, L


WORKER = r'''
import sys, warnings, json, numpy as np, os
warnings.simplefilter("ignore")
import pycauset as pc
pc.set_num_threads(int(os.environ.get("TH", "2")))
jobs = json.load(open(sys.argv[1])); start = int(sys.argv[2])
for i in range(start, len(jobs)):
    path, ref, kind, verify = jobs[i]
    print("START", i, flush=True)
    try:
        if kind == "pycauset":
            o = pc.load(path, verify=verify)
        elif kind == "npy":
            o = pc.load_npy(path)
        elif kind == "npz":
            o = pc.load_npz(path, key="a")
        elif kind == "conv":
            dst = path + ".out.npy"
            pc.convert_file(path, dst); o = pc.load_npy(dst)
        if isinstance(o, pc.CausalSet):
            e = np.asarray(pc.to_numpy(o.C))
            try: o.relation_fraction()
            except Exception: pass
        else:
            e = np.asarray(pc.to_numpy(o, allow_huge=True))
            try:
                _ = (o * 2); o.sum(); o.T; o.copy()
            except Exception: pass
        r = np.load(ref)
        ok = e.shape == r.shape and e.dtype == r.dtype and np.array_equal(e, r, equal_nan=True)
        print("RES", i, "same" if ok else "DIFF", json.dumps(f"{type(o).__name__} {getattr(o,'dtype','')} {e.shape} {e.dtype} vs {r.shape} {r.dtype}"), flush=True)
    except BaseException as ex:
        print("RES", i, "raise", json.dumps(type(ex).__name__ + ": " + str(ex)[:200]), flush=True)
print("DONE", flush=True)
'''


def main(seed, k, th):
    import numpy as np
    rng = np.random.default_rng(seed)
    origs = build(seed)
    jobs = []; meta = []
    for idx, (p, desc, kind) in enumerate(origs):
        cs, L = corruptions(p, rng, k)
        ref = p.replace(".pycauset", ".npy") if kind == "pycauset" else p.replace(".npy", "_ref.npy").replace(".npz", "_ref.npy")
        ext = {"pycauset": ".pycauset", "npy": ".npy", "npz": ".npz"}[kind]
        for j, (ck, pos, data) in enumerate(cs):
            q = f"{W}/c_{idx}_{j}{ext}"; open(q, "wb").write(data)
            if kind == "pycauset":
                v = bool(rng.random() < 0.7)
                jobs.append((q, ref, "pycauset", v)); meta.append((desc, ck, pos, L, f"load(verify={v})"))
                if rng.random() < 0.2:
                    jobs.append((q, ref, "conv", True)); meta.append((desc, ck, pos, L, "convert"))
            else:
                jobs.append((q, ref, kind, True)); meta.append((desc, ck, pos, L, kind))
    # wrong paths
    os.makedirs(f"{W}/adir.pycauset", exist_ok=True)
    open(f"{W}/empty.pycauset", "wb").close()
    np.save(f"{W}/isnpy.pycauset.npy", np.eye(2)); os.rename(f"{W}/isnpy.pycauset.npy", f"{W}/isnpy.pycauset")
    shutil.copy(origs[0][0], f"{W}/ispc.npy")
    for q, kind in [(f"{W}/nope.pycauset", "pycauset"), (f"{W}/adir.pycauset", "pycauset"), (f"{W}/empty.pycauset", "pycauset"),
                    (f"{W}/isnpy.pycauset", "pycauset"), (f"{W}/ispc.npy", "npy"), (f"{W}/nope.npy", "npy"), (f"{W}/nope.npz", "npz"),
                    (f"{W}/ispc.npy", "npz"), (f"{W}", "pycauset")]:
        jobs.append((q, origs[0][0].replace(".pycauset", ".npy"), kind, True)); meta.append(("path", kind, 0, 0, q))
    jf = f"{W}/jobs.json"; json.dump(jobs, open(jf, "w"))
    wf = f"{W}/worker.py"; open(wf, "w").write(WORKER)
    results = {}; start = 0
    while start < len(jobs):
        pr = subprocess.run([sys.executable, wf, jf, str(start)], capture_output=True, text=True, timeout=1200,
                            env=dict(os.environ, PYTHONPATH=PP, TH=str(th)))
        last = None; done = False
        for line in pr.stdout.splitlines():
            parts = line.split(" ", 3)
            if parts[0] == "START": last = int(parts[1])
            elif parts[0] == "RES": results[int(parts[1])] = (parts[2], json.loads(parts[3]))
            elif parts[0] == "DONE": done = True
        if done: break
        results[last] = ("CRASH", f"rc={pr.returncode} {pr.stderr[-300:]}")
        start = last + 1
    agg = collections.Counter(); ex = {}
    for i, (st, msg) in results.items():
        desc, ck, pos, L, how = meta[i]
        if st == "raise":
            key = (st, how.split("(")[0], ck if ck in ("trunc", "append", "garbage") else "flip", msg.split(":")[0], msg[:60])
        elif st == "same":
            key = (st, how, ck if ck in ("trunc", "append", "garbage") else "flip")
        else:
            key = (st, how, ck, desc)
        agg[key] += 1; ex.setdefault(key, f"{desc} {ck}@{pos}/{L} {how} {msg}")
    print("jobs", len(jobs), "seed", seed, "threads", th)
    for k_, c in sorted(agg.items(), key=lambda x: str(x[0])):
        print(c, k_, "|", ex[k_][:300])


if __name__ == "__main__":
    import numpy as np
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2)
