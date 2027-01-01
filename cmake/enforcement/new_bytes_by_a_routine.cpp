// Planted violation: a class built over a mapper that the routine asks for new bytes.
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/MemoryMapper.hpp"
auto planted() { return pycauset::DenseMatrix<double>(2, 2, std::make_shared<MemoryMapper>(":memory:", 32, 0, true)); }
