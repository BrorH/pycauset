import pycauset as pc, numpy as np
A = pc.matrix(np.array([[1e-150, 0.0], [0.0, 1e-150]]))
print("(1e200*A) @ (1e200*A): pc", np.asarray((1e200 * A) @ (1e200 * A)).tolist(),
      " numpy", (np.asarray(1e200 * A) @ np.asarray(1e200 * A)).tolist())        # exact: 1e100 on the diagonal
B = pc.matrix(np.array([[1e150, 0.0], [0.0, 1e150]]))
print("(1e-200*B) @ (1e-200*B): pc", np.asarray((1e-200 * B) @ (1e-200 * B)).tolist(),
      " numpy", (np.asarray(1e-200 * B) @ np.asarray(1e-200 * B)).tolist())    # exact: 1e-100 on the diagonal
x = pc.vector([1e150, 1e150])
print("(1e-200*B) @ (1e-200*x): pc", np.asarray((1e-200 * B) @ (1e-200 * x)).tolist(), " numpy", (np.asarray(1e-200 * B) @ np.asarray(1e-200 * x)).tolist())
Z = pc.matrix(np.array([[1.0, 0.0], [0.0, 0.0]])); E = pc.matrix(np.array([[0.0, 0.0], [0.0, 1.0]]))
print("(1e200*Z) @ (1e200*E): pc", np.asarray((1e200 * Z) @ (1e200 * E)).tolist(), " numpy", (np.asarray(1e200 * Z) @ np.asarray(1e200 * E)).tolist())  # exact: zeros
print("pc.sum((1e-200*B) @ (1e-200*B))", pc.sum((1e-200 * B) @ (1e-200 * B)), " trace", pc.trace((1e-200 * B) @ (1e-200 * B)))
