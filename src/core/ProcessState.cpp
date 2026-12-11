// Process-wide switches and counters that the bindings and the engine must share.
//
// They are defined here, in a .cpp, not as function-local statics of inline functions in
// headers: on Windows every DLL keeps its own copy of such a static, so a switch set through the
// bindings' copy never reaches the engine's. One definition here is one copy in every binary,
// whatever its layout.

#include "pycauset/core/AccessCounter.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include "pycauset/math/DerivedCache.hpp"

namespace pycauset {

std::atomic<bool>& lazy_enabled() {
    static std::atomic<bool> flag{true};
    return flag;
}

namespace derived_cache {
std::atomic<uint64_t>& hits() {
    static std::atomic<uint64_t> h{0};
    return h;
}
std::atomic<uint64_t>& stores() {
    static std::atomic<uint64_t> s{0};
    return s;
}
std::atomic<bool>& enabled() {
    static std::atomic<bool> e{true};
    return e;
}
std::atomic<bool>& ranges_kept() {
    static std::atomic<bool> k{false};
    return k;
}
}  // namespace derived_cache

}  // namespace pycauset

namespace pycauset::access_counter {

std::atomic<bool> g_enabled{false};
std::atomic<uint64_t> g_count{0};

}  // namespace pycauset::access_counter
