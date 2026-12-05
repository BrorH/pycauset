from _h import *
# A write into a scaled view of a Hermitian matrix that holds an infinite element (or whose factor is inf/nan)
# raises ValueError -- and afterwards the view has silently lost its factor.
H = pc.HermitianMatrix(2); H[:, :] = np.array([[np.inf, 2 + 1j], [2 - 1j, 3]])
V = -2.0 * H
show("V = -2*H            before", lambda: V)
show("V[0, 1] = 1+1j      (a valid Hermitian write)", lambda: V.__setitem__((0, 1), 1 + 1j))
show("V                   after (expected: unchanged, or -2*H with the new element)", lambda: V)
show("V.scalar            after", lambda: V.scalar)
H2 = pc.HermitianMatrix(2); H2[:, :] = np.array([[1, 2 + 1j], [2 - 1j, 3]])
W = H2 * float("inf")
show("W = H2*inf          before", lambda: W)
show("W[0, 1] = 1+1j", lambda: W.__setitem__((0, 1), 1 + 1j))
show("W                   after", lambda: W)
K = pc.SkewHermitianMatrix(2); K[0, 1] = 1 + 1j; K[0, 0] = 1j
X = K * float("inf")
show("X = K*inf (skew-Hermitian) before", lambda: X)
show("X[0, 1] = 5.0", lambda: X.__setitem__((0, 1), 5.0))
show("X                   after", lambda: X)
import pickle
H3 = pc.HermitianMatrix(2); H3[:, :] = np.array([[np.inf, 2 + 1j], [2 - 1j, 3]])
show("pickle.dumps(-2*H) with an inf diagonal element", lambda: type(pickle.loads(pickle.dumps(-2.0 * H3))).__name__)
show("pickle.dumps(H)   (unscaled: works)", lambda: type(pickle.loads(pickle.dumps(H3))).__name__)
show("(-2*H)[0:, 0:]   principal window of the scaled view", lambda: (-2.0 * H3)[0:, 0:])
show("H[0:, 0:]        (unscaled: works)", lambda: type(H3[0:, 0:]).__name__)
