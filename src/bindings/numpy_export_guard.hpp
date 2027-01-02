#pragma once

#include <atomic>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <stdexcept>

#include "bindings_common.hpp"
#include "numpy_dtypes.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/Types.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"

namespace pycauset_bindings {

// Global ceiling in bytes. -1 disables the size check.
// Note: this is a process-wide setting (matches the Python-side guard behavior).
inline std::atomic<int64_t> g_numpy_export_max_bytes{-1};

// What an export materialises (NumPy's element size, not the packed storage's), from the one
// dtype table (numpy_dtypes.hpp).
inline uint64_t numpy_output_itemsize_bytes(pycauset::DataType dt) {
    const auto* e = numpy_dtype_of(dt);
    return e ? static_cast<uint64_t>(e->itemsize) : 8;
}

inline bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return false;
    }
    if (a > (std::numeric_limits<uint64_t>::max)() / b) {
        return true;
    }
    *out = a * b;
    return false;
}

// The guard is by size only: whether the object is in RAM or in a file does not matter
// (spilling is automatic, so the user cannot predict it). An export above the ceiling
// (set_export_max_bytes) raises, and one that would not fit in free RAM less a safety margin.
// allow_huge=True skips both, not the memory the machine has: an export is an array in memory or
// a refusal, for every class, never an array over a temporary file (maintainer, 1 January 2027).
// An export the guard refuses is NumPy's MemoryError (what NumPy raises for an array it cannot
// allocate). Called with the GIL held.
[[noreturn]] inline void refuse_export(const std::string& message) {
    PyErr_SetString(PyExc_MemoryError, message.c_str());
    throw py::error_already_set();
}

// The one export check (bind_core.cpp's _export_check is the Python side's): `bytes` of a new
// NumPy array, or none to say (an element count past 64 bits).
#define PYCAUSET_EXPORT_TO_FILE \
    "For an array larger than the memory, write the matrix as a .npy file (pycauset.save, then pycauset.convert_file) and open " \
    "that with np.load(path, mmap_mode='r')"
inline void ensure_numpy_export_bytes_allowed(std::optional<uint64_t> bytes, bool allow_huge) {
    if (!bytes) refuse_export("Export to NumPy is too large. " PYCAUSET_EXPORT_TO_FILE);
    const int64_t limit = g_numpy_export_max_bytes.load();
    if (!allow_huge && limit >= 0 && *bytes > static_cast<uint64_t>(limit))
        refuse_export("Export to NumPy (" + std::to_string(*bytes) + " bytes) exceeds the set_export_max_bytes ceiling (" +
                      std::to_string(limit) + " bytes). Pass allow_huge=True to pycauset.to_numpy(...) to export anyway");
    // The free memory less half the reserve: an export is NumPy's allocation and may use
    // PyCauset's half of the reserve (with all of it, a 32-byte export was refused on a machine
    // with less free RAM than the reserve), never the machine's half. The refusal is the plan's.
    using pycauset::core::budget::Margin;
    try {
        pycauset::core::Plan::require_export(
            *bytes, allow_huge ? Margin::none : Margin::half,
            allow_huge ? PYCAUSET_EXPORT_TO_FILE
                       : "Pass allow_huge=True to pycauset.to_numpy(...) to use the safety margin too. " PYCAUSET_EXPORT_TO_FILE);
    } catch (const pycauset::storage_error& e) {
        refuse_export(e.what());
    }
}
#undef PYCAUSET_EXPORT_TO_FILE

inline void ensure_numpy_export_allowed_impl(uint64_t elem_count, pycauset::DataType dt, bool elem_overflow, bool allow_huge) {
    uint64_t bytes = 0;
    const bool over = elem_overflow || mul_overflow_u64(elem_count, numpy_output_itemsize_bytes(dt), &bytes);
    ensure_numpy_export_bytes_allowed(over ? std::nullopt : std::optional<uint64_t>(bytes), allow_huge);
}

inline void ensure_numpy_export_allowed(const pycauset::MatrixBase& mat, bool allow_huge) {
    const uint64_t rows = mat.rows();
    const uint64_t cols = mat.cols();
    uint64_t elems = 0;
    const bool overflow = mul_overflow_u64(rows, cols, &elems);
    ensure_numpy_export_allowed_impl(elems, mat.get_data_type(), overflow, allow_huge);
}

inline void ensure_numpy_export_allowed(const pycauset::VectorBase& v, bool allow_huge) {
    ensure_numpy_export_allowed_impl(v.size(), v.get_data_type(), /*elem_overflow=*/false, allow_huge);
}

}  // namespace pycauset_bindings
