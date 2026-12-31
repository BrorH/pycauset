// The reductions' kernels (ReduceKernels.hpp) for the compute type double.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<double>;
template struct LineReductions<double>;
}  // namespace pycauset
