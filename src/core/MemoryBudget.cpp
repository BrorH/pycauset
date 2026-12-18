// The memory budget; see include/pycauset/core/MemoryBudget.hpp.
#include "pycauset/core/MemoryBudget.hpp"

#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryGovernor.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <string>

namespace pycauset::core::budget {

namespace {
std::atomic<uint64_t> g_claimed{0};

// The governor's figure less what `margin` keeps back.
uint64_t free_less(uint64_t keep) {
    const uint64_t avail = MemoryGovernor::instance().get_available_system_ram();
    return avail > keep ? avail - keep : 0;
}
}  // namespace

uint64_t claimed() { return g_claimed.load(std::memory_order_relaxed); }

bool known() { return MemoryGovernor::instance().get_available_system_ram() != 0; }

uint64_t room() { return free_less(MemoryGovernor::instance().get_safety_margin() + claimed()); }

bool fits(uint64_t bytes, Margin margin) {
    const uint64_t r = margin == Margin::none ? free_less(claimed()) : room();
    return bytes < r;
}

uint64_t derived_share() { return room() / 2; }

Claim::Claim(uint64_t min, uint64_t want, const char* what) {
    want = std::max(want, min);
    uint64_t r = room();
    switch (MemoryGovernor::instance().pressure()) {
        case MemoryPressure::high: r = 0; break;
        case MemoryPressure::rising: r /= 2; break;
        default: break;
    }
    if (min > room()) {
        char msg[320];
        std::snprintf(msg, sizeof msg,
                      "%s: needs at least %.1f MB of working memory and %.1f MB are free above the memory "
                      "reserve; refused before anything was allocated",
                      what, static_cast<double>(min) / 1e6, static_cast<double>(room()) / 1e6);
        throw pycauset::storage_error(msg);
    }
    bytes_ = std::clamp(r, min, want);
    g_claimed.fetch_add(bytes_, std::memory_order_relaxed);
}

Claim::~Claim() { g_claimed.fetch_sub(bytes_, std::memory_order_relaxed); }

}  // namespace pycauset::core::budget
