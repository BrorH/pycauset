// The reductions' kernels (ReduceKernels.hpp) for the compute type uint32_t.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<uint32_t>;
template struct LineReductions<uint32_t>;
}  // namespace pycauset
