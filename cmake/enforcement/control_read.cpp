// The control for the planted violations: the same headers and flags, asking the storage only its
// shape. It must compile, or the planted cases would fail for another reason and prove nothing.
#include "pycauset/matrix/DenseMatrix.hpp"
unsigned long long control(const pycauset::DenseMatrix<double>& m) { return m.rows(); }
