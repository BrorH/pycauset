// The control for the planted violations: the same headers and flags, reading only. It must
// compile, or the planted cases would fail for another reason and prove nothing.
#include "pycauset/matrix/DenseMatrix.hpp"
double control(const pycauset::DenseMatrix<double>& m) { return m.data()[0]; }
