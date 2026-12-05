from _h import *
a = np.array([-0.0, 1.0], dtype=np.float16)
show("pc    float16 [-0., 1.] != 1e-20", lambda: pc.vector(a) != 1e-20)
show("numpy float16 [-0., 1.] != 1e-20   (NumPy 2 rounds 1e-20 to float16 0)", lambda: a != 1e-20)
b = np.array([0.0, 2.0], dtype=np.float32)
show("pc    float32 [0, 2] * 1e300        (factor kept in double)", lambda: pc.vector(b) * 1e300)
with np.errstate(all="ignore"):
    show("numpy float32 [0, 2] * 1e300        (1e300 -> float32 inf)", lambda: b * 1e300)
c = np.array([-65504.0], dtype=np.float16)
show("pc    float16 [-65504] / 1e10", lambda: pc.vector(c) / 1e10)
with np.errstate(all="ignore"):
    show("numpy float16 [-65504] / 1e10", lambda: c / 1e10)
