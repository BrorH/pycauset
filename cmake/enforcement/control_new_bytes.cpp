// Control of the NewBytes violations: a class over a mapper made with the key that was handed on.
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/MemoryMapper.hpp"
auto planted(pycauset::key::NewBytes made) { return pycauset::DenseMatrix<double>(2, 2, std::make_shared<MemoryMapper>(made, ":memory:", 32)); }
