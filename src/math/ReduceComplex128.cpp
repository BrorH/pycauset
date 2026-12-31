// The reductions' kernels (ReduceKernels.hpp) for the compute type std::complex<double>.
#include "ReduceLines.hpp"
#include "ReduceWhole.hpp"

namespace pycauset {
template struct WholeReductions<std::complex<double>>;
template struct LineReductions<std::complex<double>>;
}  // namespace pycauset
