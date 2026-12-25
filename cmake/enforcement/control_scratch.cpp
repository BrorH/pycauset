// The control for the pool's planted violations: a kernel's working memory as PoolScratch (charged
// to the call's plan) compiles outside core.
#include "pycauset/core/BufferPool.hpp"
double control_scratch() {
    const pycauset::core::PoolScratch<double> s(1 << 10);
    return s.get()[0];
}
