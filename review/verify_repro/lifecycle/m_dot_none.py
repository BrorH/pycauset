import pycauset as pc
pc.set_num_threads(2)
v = pc.vector([1.0, 2.0])
print("calling"); pc.dot(v, None)   # also v.dot(None)
print("not reached")
