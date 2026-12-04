// Process-wide switches and counters that the bindings and the engine must share.
//
// They used to be function-local statics of inline functions in headers. On Linux and macOS the
// dynamic linker merges those into one object per process; on Windows every DLL (here
// pycauset_core.dll and _pycauset.pyd) keeps its own, so `_set_lazy(False)` and the derived-cache
// counters reached the bindings' copy and the engine never saw them (the Windows run). Defined
// once here, in the core library; WINDOWS_EXPORT_ALL_SYMBOLS exports the functions.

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
