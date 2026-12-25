// Planted violation: writing through the read pointer (data() without a key is const).
#include "pycauset/matrix/DenseMatrix.hpp"
void planted(pycauset::DenseMatrix<double>& m) { m.data()[0] = 1.0; }
