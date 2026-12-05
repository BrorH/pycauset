# A shape whose byte count passes 2**64 is accepted: the byte count wraps, the object gets
# little or no storage (":memory:"), and element access reads outside it (garbage or a crash).
#   python c01_shape_bytes_wrap.py vec|mat|diag
# (pc.zeros((2**50, 2**10), "float32"), 2**62 bytes without a wrap, is refused as it should be.)
import sys
import pycauset as pc
case = sys.argv[1] if len(sys.argv) > 1 else "vec"
if case == "vec":
    Z = pc.zeros((2**61,))              # 2**61 float64 = 2**64 bytes -> 0
    key = 2**20
elif case == "mat":
    Z = pc.zeros((2**60, 2))            # 2**64 bytes -> 0
    key = (2**20, 0)
else:
    Z = pc.DiagonalMatrix(2**61)        # 2**64 bytes -> 0
    key = (2**20, 2**20)
print(type(Z).__name__, Z.shape, Z.dtype, "backing", Z.get_backing_file(), flush=True)
print("element", key, "of a zeros object:", Z[key], flush=True)   # expected 0.0 (or a refusal at construction)
