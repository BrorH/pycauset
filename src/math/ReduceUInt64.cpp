// The reductions' kernels (ReduceKernels.hpp) for the compute type uint64_t.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<uint64_t>;
template struct LineReductions<uint64_t>;
}  // namespace pycauset
