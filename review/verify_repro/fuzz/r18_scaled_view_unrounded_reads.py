from _h import *
# A lazily scaled float16 / float32 view: np.asarray rounds factor*element to the dtype, but element reads, max/min,
# value_bounds and consumers that compute in a wider dtype use the unrounded double product.
a = np.array([1.1, 2.3], dtype=np.float16)
v = pc.vector(a) * 1.3
show("np.asarray(v)        (float16 values)", lambda: [float(x) for x in np.asarray(v)])
show("v[0], v.max(), v.value_bounds", lambda: (v[0], v.max(), v.value_bounds))
show("float(np.asarray(v)[1]) == v.max()", lambda: float(np.asarray(v)[1]) == v.max())
one = pc.vector(np.array([True, True]))
show("np.asarray(v - one)             (uses the unrounded values)", lambda: [float(x) for x in np.asarray(v - one)])
show("np.asarray(materialize-like copy - one)", lambda: [float(x) for x in np.asarray(pc.vector(np.asarray(v)) - one)])
