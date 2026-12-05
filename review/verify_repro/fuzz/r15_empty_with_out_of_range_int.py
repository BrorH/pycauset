from _h import *
show("empty int16 vector + 1", lambda: pc.vector(np.zeros(0, np.int16)) + 1)
show("empty int16 vector + (-2147483649)", lambda: pc.vector(np.zeros(0, np.int16)) + (-2147483649))
show("empty bool vector - 65536", lambda: pc.vector(np.zeros(0, bool)) - 65536)
show("256 + empty bool vector", lambda: 256 + pc.vector(np.zeros(0, bool)))
show("int16 vector [1] + (-2147483649)  (non-empty works)", lambda: pc.vector(np.ones(1, np.int16)) + (-2147483649))
