// A bound on an operation's own storage; see include/pycauset/core/TempBudget.hpp.
#include "pycauset/core/TempBudget.hpp"

#include "pycauset/core/Errors.hpp"

#include <atomic>
#include <cstdio>
#include <string>

namespace pycauset::core {

namespace {
// Per thread: the operation is computed on the thread that called it (its parallel loops create
// no storage).
thread_local int t_depth = 0;
thread_local int t_paused = 0;
thread_local uint64_t t_limit = 0;
thread_local uint64_t t_used = 0;
thread_local const char* t_op = "";

std::string human(uint64_t bytes) {
    char b[32];
    const double v = static_cast<double>(bytes);
    if (v >= 1e9) std::snprintf(b, sizeof b, "%.1f GB", v / 1e9);
    else std::snprintf(b, sizeof b, "%.1f MB", v / 1e6);
    return b;
}
}  // namespace

TempBudget::TempBudget(uint64_t bytes, const char* op) {
    if (t_depth++ == 0) {
        t_limit = bytes;
        t_used = 0;
        t_op = op;
    }
}

TempBudget::~TempBudget() { --t_depth; }

namespace {
std::atomic<double> g_ram_fraction{0.5};
}
double temp_budget_ram_fraction() { return g_ram_fraction.load(); }
double set_temp_budget_ram_fraction(double f) { return g_ram_fraction.exchange(f); }

TempBudgetPause::TempBudgetPause() { ++t_paused; }
TempBudgetPause::~TempBudgetPause() { --t_paused; }

void temp_budget_charge(uint64_t bytes) {
    if (t_depth == 0 || t_paused != 0) return;
    t_used += bytes;
    if (t_used > t_limit) {
        throw pycauset::storage_error(
            std::string(t_op) + ": refused: computing it this way would create " + human(t_used) +
            " of temporary storage, more than its operands justify (the limit is " + human(t_limit) +
            ", the larger of the operands' own size and a fraction of the free memory): it would fill the machine's memory and disk. Nothing was computed "
            "(please report the call: the route does not scale to this size)");
    }
}

}  // namespace pycauset::core
