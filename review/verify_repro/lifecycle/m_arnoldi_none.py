import pycauset as pc
pc.set_num_threads(2)
print("calling"); pc.eigvals_arnoldi(None, 1)
print("not reached")
