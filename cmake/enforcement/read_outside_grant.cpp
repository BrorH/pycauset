// Planted violation: a file that no list names reads a matrix's bytes through its own pointer,
// past the value reader and the stored-rows source.
#include "pycauset/matrix/DenseMatrix.hpp"
double planted(const pycauset::DenseMatrix<double>& m) { return m.data(PYCAUSET_READ)[0]; }
