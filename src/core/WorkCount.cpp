#include "pycauset/core/WorkCount.hpp"

#include <atomic>
#include <iterator>

namespace pycauset::work {
namespace {
std::atomic<double> g_of[kRoutes]{};
static_assert(std::size(kRouteNames) == kRoutes);
}  // namespace

void add(double units, Route route) { g_of[static_cast<int>(route)].fetch_add(units, std::memory_order_relaxed); }
double of(Route route) { return g_of[static_cast<int>(route)].load(std::memory_order_relaxed); }
double total() {
    double sum = 0.0;
    for (const auto& g : g_of) sum += g.load(std::memory_order_relaxed);
    return sum;
}

}  // namespace pycauset::work
