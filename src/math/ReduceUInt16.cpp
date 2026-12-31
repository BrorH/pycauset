// The reductions' kernels (ReduceKernels.hpp) for the compute type uint16_t.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<uint16_t>;
template struct LineReductions<uint16_t>;
}  // namespace pycauset
