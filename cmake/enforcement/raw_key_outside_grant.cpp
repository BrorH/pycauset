// Planted violation (LAYER_ENFORCEMENT.md §6): a file of the repository that no list names takes
// the key to a matrix's storage. It must not compile; Enforcement.cmake fails the configure if it does.
#include "pycauset/matrix/DenseMatrix.hpp"
void planted(pycauset::DenseMatrix<double>& m) { m.data(PYCAUSET_RAW)[0] = 1.0; }
