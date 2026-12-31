// The reductions' kernels (ReduceKernels.hpp) for the compute type uint8_t.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<uint8_t>;
template struct LineReductions<uint8_t>;
}  // namespace pycauset
