# (From the review of PR 542, project file handoff/review-part13/t542.py.)
# PR 542: a fill whose gate copied the storage (copy on write) or of a fresh copy (A.copy()):
# the copy is written through the mapping, then the fill takes the explicit route over it.
import pickle

import pycauset as pc

import numpy as np

nat = pc._native
thr = nat._set_thread_placement(-1)
nat._set_thread_placement(0)
ex = nat._explicit_reads()
nat._set_explicit_reads(ex[0], 0)
nat._set_derived_cache(False)
n = 1500
a = np.random.default_rng(0).standard_normal((n, n))


def run(label, make):
    for mode in (2, 1, 0):
        nat._set_explicit_writes(mode)
        X, keep = make()
        nat._debug_kernel_log_start()
        X.fill(0.5)
        log = sorted({k for k in nat._debug_kernel_log_stop() if k.startswith("io.write.")})
        ok = np.array_equal(np.asarray(X), np.full((n, n), 0.5))
        okk = keep is None or np.array_equal(np.asarray(keep), a.T)
        print(f"{label:32s} mode {mode}: values {'ok' if ok else 'WRONG'}, other {'ok' if okk else 'WRONG'}, log {log}")


def cow():
    A = pc.matrix(a)
    V = A.T
    return A, V  # A's storage shared with V: fill copies first


def copied():
    A = pc.matrix(a)
    B = A.copy()
    return B, None  # B: a fresh file written through the mapping by pack_as


run("fill with a view alive (cow)", cow)
run("fill of A.copy()", copied)


def imported():
    return pc.matrix(a), None  # NumPy import into a new file, through the mapping


def unpickled():
    A = pc.matrix(a)
    s = pickle.dumps(A)
    del A
    return pickle.loads(s), None  # unpickle: the payload copied through the mapping


run("fill of pc.matrix(numpy)", imported)
run("fill of pickle.loads(...)", unpickled)
