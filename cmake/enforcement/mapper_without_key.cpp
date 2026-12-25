// Planted violation: the mapping's writable bytes asked for without a key.
#include <cstring>
#include "pycauset/matrix/DenseMatrix.hpp"
void planted(pycauset::DenseMatrix<double>& m) { std::memset(m.require_mapper()->get_data(), 0, 8); }
