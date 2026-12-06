import numpy as np, os, sys, time
sys.path.insert(0, '/tmp/claude-0/s/420303154837/scratchpad/snap2')
import pycauset as pc

def dense(M):
    return np.asarray(pc.to_numpy(M))

def order_from_coords(X):
    t = X[:, 0]; x = X[:, 1:]
    dt = t[None, :] - t[:, None]
    dx2 = ((x[None, :, :] - x[:, None, :]) ** 2).sum(-1)
    return (dt > 0) & (dt * dt > dx2)

def closure(A):
    A = A.astype(bool).copy()
    n = len(A)
    if n == 0: return A
    while True:
        B = A | ((A.astype(np.float32) @ A.astype(np.float32)) > 0)
        if (B == A).all(): return A
        A = B

def links(C):
    if len(C) == 0: return C.copy()
    P = (C.astype(np.float32) @ C.astype(np.float32)) > 0
    return C & ~P

def ranks(C):
    # rank r[j] = longest chain ending at j (1-based); assumes DAG; any labelling: use topo order
    n = len(C)
    indeg = C.sum(0).astype(int)
    order = []
    from collections import deque
    q = deque([i for i in range(n) if indeg[i] == 0])
    while q:
        i = q.popleft(); order.append(i)
        for j in np.nonzero(C[i])[0]:
            indeg[j] -= 1
            if indeg[j] == 0: q.append(j)
    if len(order) != n: raise ValueError('cycle')
    r = np.zeros(n, int)
    for j in order:
        p = np.nonzero(C[:, j])[0]
        r[j] = 1 + (r[p].max() if len(p) else 0)
    return r

def layers(C):
    r = ranks(C)
    if len(r) == 0: return []
    return [np.nonzero(r == k)[0] for k in range(1, r.max() + 1)]

def longest_chain_doc(C):
    # docs: end at first element (by index) of largest rank, each step back the first predecessor one rank below
    r = ranks(C)
    if len(r) == 0: return np.array([], int)
    h = r.max()
    cur = int(np.nonzero(r == h)[0][0])
    ch = [cur]
    while r[cur] > 1:
        p = [i for i in np.nonzero(C[:, cur])[0] if r[i] == r[cur] - 1]
        cur = int(p[0]); ch.append(cur)
    return np.array(ch[::-1])

def kchain_counts(C, kmax):
    # number of chains with k elements = sum of entries of C^(k-1) for k>=2 ; uses python ints
    n = len(C)
    out = [n]
    M = C.astype(object)
    P = M.copy()
    for k in range(2, kmax + 1):
        out.append(int(P.sum()))
        P = P.dot(M)
    return out

def matpow_obj(C, k):
    M = C.astype(object); n = len(C)
    R = np.eye(n, dtype=int).astype(object)
    for _ in range(k): R = R.dot(M)
    return R
