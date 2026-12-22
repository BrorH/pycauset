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
// (spilling is automatic, so the user cannot predict it). With a ceiling set
// (set_export_max_bytes), an export above it raises; without one, an export that would not fit
// in free RAM raises. allow_huge=True skips the check.
// An export the guard refuses is NumPy's MemoryError (what NumPy raises for an array it cannot
// allocate). Called with the GIL held.
[[noreturn]] inline void refuse_export(const std::string& message) {
    PyErr_SetString(PyExc_MemoryError, message.c_str());
    throw py::error_already_set();
}

// The one export check (bind_core.cpp's _export_check is the Python side's): `bytes` of a new
// NumPy array, or none to say (an element count past 64 bits).
inline void ensure_numpy_export_bytes_allowed(std::optional<uint64_t> bytes) {
    const char* hint = "Pass allow_huge=True to pycauset.to_numpy(...) to export anyway";
    if (!bytes) refuse_export(std::string("Export to NumPy is too large. ") + hint);
    const int64_t limit = g_numpy_export_max_bytes.load();
    if (limit >= 0) {
        if (*bytes > static_cast<uint64_t>(limit))
            refuse_export("Export to NumPy (" + std::to_string(*bytes) + " bytes) exceeds the set_export_max_bytes ceiling (" +
                          std::to_string(limit) + " bytes). " + hint);
        return;
    }
    // The free memory less half the reserve: an export is NumPy's allocation and may use
    // PyCauset's half of the reserve (with all of it, a 32-byte export was refused on a machine
    // with less free RAM than the reserve), never the machine's half. The refusal is the budget's.
    if (!pycauset::core::Plan::export_fits(*bytes)) {
        try {
            pycauset::core::budget::refuse("Export to NumPy", *bytes, "the new array", hint, pycauset::core::budget::Margin::half);
        } catch (const pycauset::storage_error& e) {
            refuse_export(e.what());
        }
    }
}

inline void ensure_numpy_export_allowed_impl(uint64_t elem_count, pycauset::DataType dt, bool elem_overflow) {
    uint64_t bytes = 0;
    const bool over = elem_overflow || mul_overflow_u64(elem_count, numpy_output_itemsize_bytes(dt), &bytes);
    ensure_numpy_export_bytes_allowed(over ? std::nullopt : std::optional<uint64_t>(bytes));
}

inline void ensure_numpy_export_allowed(const pycauset::MatrixBase& mat) {
    const uint64_t rows = mat.rows();
    const uint64_t cols = mat.cols();
    uint64_t elems = 0;
    const bool overflow = mul_overflow_u64(rows, cols, &elems);
    ensure_numpy_export_allowed_impl(elems, mat.get_data_type(), overflow);
}

inline void ensure_numpy_export_allowed(const pycauset::VectorBase& v) {
    ensure_numpy_export_allowed_impl(v.size(), v.get_data_type(), /*elem_overflow=*/false);
}

}  // namespace pycauset_bindings
