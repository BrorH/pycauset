// The reductions' kernels (ReduceKernels.hpp) for the compute type int64_t.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<int64_t>;
template struct LineReductions<int64_t>;
}  // namespace pycauset
