// The reductions' kernels (ReduceKernels.hpp) for the compute type std::complex<float>.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<std::complex<float>>;
template struct LineReductions<std::complex<float>>;
}  // namespace pycauset
