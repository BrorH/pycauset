#pragma once

#include <atomic>
#include <cstdint>

// Counts calls to the virtual per-element accessors (MatrixBase/VectorBase get/set_element_as_*).
// Off by default (one relaxed load per call). The operation atlas enables it to classify a
// code path as "generic" (one virtual call per element) without anyone tagging the path.
// Counts across all threads, so OpenMP loops are included.
// Windows: data exported from a DLL must be declared dllimport where it is used (the bindings,
// the C++ tests); WINDOWS_EXPORT_ALL_SYMBOLS covers functions only. CMake defines
// pycauset_core_EXPORTS while it builds the core library.
#if defined(_WIN32)
#  if defined(pycauset_core_EXPORTS)
#    define PYCAUSET_CORE_DATA __declspec(dllexport)
#  else
#    define PYCAUSET_CORE_DATA __declspec(dllimport)
#  endif
#else
#  define PYCAUSET_CORE_DATA
#endif

namespace pycauset::access_counter {

PYCAUSET_CORE_DATA extern std::atomic<bool> g_enabled;
PYCAUSET_CORE_DATA extern std::atomic<uint64_t> g_count;

inline void hit() {
    if (g_enabled.load(std::memory_order_relaxed)) {
        g_count.fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace pycauset::access_counter
