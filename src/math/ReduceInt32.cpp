// The reductions' kernels (ReduceKernels.hpp) for the compute type int32_t.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<int32_t>;
template struct LineReductions<int32_t>;
}  // namespace pycauset
