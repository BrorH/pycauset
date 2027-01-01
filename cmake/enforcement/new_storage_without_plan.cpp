// Planted violation: new storage made by its class, with a key made here.
#include "pycauset/core/ObjectFactory.hpp"
pycauset::DenseMatrix<double> planted() { return pycauset::DenseMatrix<double>(pycauset::key::New(), 2, 2); }
