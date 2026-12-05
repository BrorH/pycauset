import pycauset as pc
pc.debug_mode = True
A = pc.zeros((2000, 2000), dtype=pc.float64)   # README: prints "[pycauset] allocated DenseMatrix (float64) 2000x2000 float64 RAM"
C = A @ A                                       # README: prints "[pycauset] matmul ... : 1.2s"
print("-- nothing above this line on stderr; pc.matmul does print:")
D = pc.matmul(A, A)
