#include "pycauset/core/WorkCount.hpp"

#include <atomic>

namespace pycauset::work {
namespace {
std::atomic<double> g_total{0.0};
}

void add(double units) { g_total.fetch_add(units, std::memory_order_relaxed); }
double total() { return g_total.load(std::memory_order_relaxed); }

}  // namespace pycauset::work
