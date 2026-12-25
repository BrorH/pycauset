// Planted violation: a key made without a grant.
#include "pycauset/matrix/DenseMatrix.hpp"
void planted(pycauset::DenseMatrix<double>& m) { m.data(pycauset::key::Raw{})[0] = 1.0; }
