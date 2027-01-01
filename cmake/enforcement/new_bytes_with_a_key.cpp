// Planted violation: new bytes, with a key made here.
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/core/MemoryMapper.hpp"
auto planted() { return std::make_shared<MemoryMapper>(pycauset::key::NewBytes(), ":memory:", 32); }
