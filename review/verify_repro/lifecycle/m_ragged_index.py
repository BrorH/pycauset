import pycauset as pc
pc.set_num_threads(2)
v = pc.vector([1.0, 2.0])
print("calling"); v[[0, [1]]]   # NumPy: ValueError (inhomogeneous shape)
print("not reached")
