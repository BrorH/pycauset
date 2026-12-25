// Planted violation: the mapping's bytes read without a key.
#include "pycauset/matrix/DenseMatrix.hpp"
char planted(const pycauset::DenseMatrix<double>& m) { return *static_cast<const char*>(m.require_mapper()->get_data()); }
