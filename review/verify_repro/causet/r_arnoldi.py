import pycauset as pc, numpy as np, warnings
warnings.simplefilter('ignore')
from pycauset import synthetic as sy
print('1. zero matrix (a causal set with no relations), n >= 3:')
for n in (2, 3, 50):
    C = sy.antichain(n).C
    try: print(f'   n={n}: eigvals_arnoldi(0.5*(C - C.T), 1) ->', np.asarray(pc.eigvals_arnoldi(0.5 * (C - C.T), 1)))
    except Exception as e: print(f'   n={n}: RAISES {type(e).__name__}: {e}   (expected [0.])')
try: print('   pc.zeros((30,30)):', np.asarray(pc.eigvals_arnoldi(pc.zeros((30, 30)), 2)))
except Exception as e: print(f'   pc.zeros((30,30)): RAISES {type(e).__name__}: {e}')
print('2. the causal matrix itself (strictly upper triangular: every eigenvalue is exactly 0):')
for n, sd in [(60, 1), (500, 2), (2000, 3)]:
    C = pc.causet(n=n, seed=sd).C
    for tol in (1e-6, 1e-10):
        try: w = np.asarray(pc.eigvals_arnoldi(C, 2, tol=tol)); print(f'   n={n} tol={tol}: eigvals_arnoldi(C, 2) -> {w}  |w| = {np.abs(w)}   (exact: 0, 0; pc.eigvals(C) max |w| = {np.abs(np.asarray(pc.eigvals(C))).max() if n <= 500 else "skipped"})')
        except Exception as e: print(f'   n={n} tol={tol}: RAISES {type(e).__name__}: {e}')
print('3. k handling differs between the solvers:')
C = pc.causet(n=20, seed=1).C; D = 0.5 * (C - C.T)
for f, k in [(pc.eigvals_arnoldi, 2.5), (pc.eigvals_arnoldi, '2'), (pc.eigvals_skew, 2.0), (pc.eigvals_arnoldi, 21), (pc.eigvals_skew, 21)]:
    try: print(f'   {f.__name__}(D, {k!r}) -> length', len(np.asarray(f(D, k))))
    except Exception as e: print(f'   {f.__name__}(D, {k!r}) RAISES {type(e).__name__}: {str(e)[:110]}'.replace('\n', ' '))
for tol in (0, -1.0, float('nan')):
    try: pc.eigvals_arnoldi(D, 2, tol=tol)
    except Exception as e: print(f'   tol={tol}: {type(e).__name__}: {e}')
