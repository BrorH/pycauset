// The reductions' kernels (ReduceKernels.hpp) for the compute type int16_t.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<int16_t>;
template struct LineReductions<int16_t>;
}  // namespace pycauset
