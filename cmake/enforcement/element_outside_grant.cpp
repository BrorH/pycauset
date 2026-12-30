// Planted violation: a file that no list names reads a matrix one value a call, through a template
// (a kernel's usual form): the accessor's default argument is the location of the call in it.
#include "pycauset/matrix/DenseMatrix.hpp"
template <class M> auto planted(const M& m) { return m.get(0, 0); }
template auto planted(const pycauset::DenseMatrix<double>&);
