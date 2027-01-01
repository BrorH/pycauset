// Planted violation: new storage asked of the factory, past the plan that makes it (core::Plan::make).
#include "pycauset/core/ObjectFactory.hpp"
auto planted() { return pycauset::ObjectFactory::make(pycauset::core::Shape::of<double>(2, 2), pycauset::core::How::Placed); }
