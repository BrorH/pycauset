// Planted violation: writing through a keyless pointer (data() takes a key, read or write).
#include "pycauset/matrix/DenseMatrix.hpp"
void planted(pycauset::DenseMatrix<double>& m) { m.data()[0] = 1.0; }
