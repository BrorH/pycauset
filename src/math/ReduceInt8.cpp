// The reductions' kernels (ReduceKernels.hpp) for the compute type int8_t.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<int8_t>;
template struct LineReductions<int8_t>;
}  // namespace pycauset
