// Planted violation: a key asked for under another file's name. The key reads the file from the
// compiler (std::source_location), so there is no name to pass.
#include "pycauset/matrix/DenseMatrix.hpp"
void planted(pycauset::DenseMatrix<double>& m) { m.data(pycauset::key::Raw::here("src/core/Stored.cpp"))[0] = 1.0; }
