// The reductions' kernels (ReduceKernels.hpp) for the compute type float.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<float>;
template struct LineReductions<float>;
}  // namespace pycauset
