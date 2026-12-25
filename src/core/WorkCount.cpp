#include "pycauset/core/WorkCount.hpp"

#include <atomic>

namespace pycauset::work {
namespace {
std::atomic<double> g_of[2]{0.0, 0.0};
}

void add(double units, Kind kind) { g_of[static_cast<int>(kind)].fetch_add(units, std::memory_order_relaxed); }
double of(Kind kind) { return g_of[static_cast<int>(kind)].load(std::memory_order_relaxed); }
double total() { return of(Kind::library) + of(Kind::kernels); }

}  // namespace pycauset::work
