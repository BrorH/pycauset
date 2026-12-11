#pragma once

#include "pycauset/compute/cpu/CpuSolver.hpp"

namespace pycauset {

// The process's compute device, as the entry functions (math/) reach it: a singleton holding
// the CPU solver, whose kernels do all the work.
class ComputeContext {
public:
    static ComputeContext& instance();
    CpuSolver* get_device() { return &cpu_; }

private:
    ComputeContext() = default;
    CpuSolver cpu_;
};

}  // namespace pycauset
