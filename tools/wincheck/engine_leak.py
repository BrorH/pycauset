"""Disk space an engine run leaves taken after it exits (the PC's recipe, 2026-12-23), by variant.

    PYTHONPATH=TREE/python python engine_leak.py DIR N VARIANT [VARIANT ...]

Each variant runs in a fresh child with DIR as the backing directory and the working directory:
    A = pc.full((N, N), 0.5, storage='disk'); A[0, 0]
    pc._native._set_explicit_writes(0); C = A + 1.0; C[0, 0]   (then exit)
under a memory limit of LIMIT bytes (env, default 1e9). The volume's free space is read before,
right after the child exits, and 60 / 180 / 300 s later; "lost" is what is still missing then.
Variants (combinable with '+'): default, noreads (_set_explicit_reads(0)), nohints
(_set_io_hints(False, False, False)), nobehind (write-behind off), noahead (read-ahead off),
del (del C, A before the exit), save (pc.save(C) to a file
the parent deletes 30 s after the exit), kill (the child is killed right after C[0, 0]).
"""
import json
import os
import shutil
import subprocess
import sys
import time

CHILD = r"""
import os, sys, time, warnings
warnings.simplefilter("ignore")
import pycauset as pc
n, variant = int(sys.argv[1]), sys.argv[2].split("+")
pc.set_backing_dir(os.getcwd())
pc.set_memory_limit(int(float(os.environ.get("LIMIT", "1e9"))))
if "noreads" in variant: pc._native._set_explicit_reads(0)
if "nohints" in variant: pc._native._set_io_hints(False, False, False)
if "nobehind" in variant: pc._native._set_io_hints(False, True, True)
if "noahead" in variant: pc._native._set_io_hints(True, False, True)
t = time.perf_counter()
A = pc.full((n, n), 0.5, storage="disk"); A[0, 0]
pc._native._set_explicit_writes(0)
C = A + 1.0; C[0, 0]
print("DONE %.1f s %s" % (time.perf_counter() - t, C.backing_file), flush=True)
if "save" in variant:
    pc.save(C, os.path.join(os.getcwd(), "saved.pycauset"))
    print("SAVED", flush=True)
if "kill" in variant:
    time.sleep(3600)
if "del" in variant:
    del C, A
"""


def free(d):
    return shutil.disk_usage(d).free


def main():
    d, n, variants = os.path.abspath(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    os.makedirs(d, exist_ok=True)
    out = []
    for v in variants:
        f0 = free(d)
        t0 = time.perf_counter()
        p = subprocess.Popen([sys.executable, "-c", CHILD, str(n), v], cwd=d, stdout=subprocess.PIPE, text=True)
        said = p.stdout.readline().strip()
        if "kill" in v:
            p.kill()
        rest = p.stdout.read()
        p.wait()
        run_s = time.perf_counter() - t0
        rec = {"variant": v, "n": n, "matrix_gb": round(n * n * 8 / 1e9, 2), "said": said, "rc": p.returncode,
               "run_s": round(run_s, 1), "free_before_gb": round(f0 / 1e9, 2)}
        saved = os.path.join(d, "saved.pycauset")
        if os.path.exists(saved):
            rec["lost_with_saved_file_gb"] = round((f0 - free(d)) / 1e9, 2)
            time.sleep(30)
            os.remove(saved)  # (DeleteFileW: a POSIX delete on current Windows)
        t1 = time.perf_counter()
        rec["lost_at_exit_gb"] = round((f0 - free(d)) / 1e9, 2)
        for at in (60, 180, 300):
            time.sleep(max(0, at - (time.perf_counter() - t1)))
            rec[f"lost_{at}s_gb"] = round((f0 - free(d)) / 1e9, 2)
        rec["visible_files"] = [(e.name, e.stat().st_size) for e in os.scandir(d) if e.is_file()]
        print(json.dumps(rec), flush=True)
        out.append(rec)
    if os.environ.get("OUT"):
        with open(os.path.join(os.environ["OUT"], f"engine_leak_{os.getpid()}.json"), "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
