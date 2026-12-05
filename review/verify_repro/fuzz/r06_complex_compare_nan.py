from _h import *
n = np.array([complex(np.inf, np.nan), complex(1, np.nan), complex(-5, np.nan), complex(2, np.nan), 3 + 0j])
c = pc.vector(n)
for op in ["<", "<=", ">", ">="]:
    show("pc    c %s 2" % op, lambda: eval("c %s 2" % op))
    show("numpy n %s 2" % op, lambda: eval("n %s 2" % op))
