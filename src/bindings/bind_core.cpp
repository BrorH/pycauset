// Bindings of the engine's settings and small helpers: threads, the buffer pool, memory
// budget, sums and extremes, casts, the promotion resolver, lazy results, the memory governor.
#include "pycauset/compute/cpu/Blas.hpp"
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include "bindings_common.hpp"
#include "element_conversion.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/math/Scans.hpp"
#include "pycauset/core/ScalarUtils.hpp"

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/Gather.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/DenseVector.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include <algorithm>
#include <cstring>
#include <cctype>
#include <optional>
#include <string>

bool is_matrix_object(py::handle obj) {
    const py::handle type = PYCAUSET_PY_ONCE(
        py::reinterpret_borrow<py::object>(py::detail::get_type_handle(typeid(pycauset::MatrixBase), true)));
    return PyObject_TypeCheck(obj.ptr(), reinterpret_cast<PyTypeObject*>(type.ptr())) != 0;
}
bool is_vector_object(py::handle obj) {
    const py::handle type = PYCAUSET_PY_ONCE(
        py::reinterpret_borrow<py::object>(py::detail::get_type_handle(typeid(pycauset::VectorBase), true)));
    return PyObject_TypeCheck(obj.ptr(), reinterpret_cast<PyTypeObject*>(type.ptr())) != 0;
}

namespace {

inline std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

inline pycauset::promotion::BinaryOp parse_op(const std::string& s_raw) {
    const std::string s = to_lower(s_raw);
    if (s == "add") return pycauset::promotion::BinaryOp::Add;
    if (s == "subtract" || s == "sub") return pycauset::promotion::BinaryOp::Subtract;
    if (s == "elementwise_multiply" || s == "elem_mul" || s == "mul") return pycauset::promotion::BinaryOp::ElementwiseMultiply;
    if (s == "divide" || s == "truediv" || s == "elementwise_divide" || s == "div") return pycauset::promotion::BinaryOp::Divide;
    if (s == "matmul") return pycauset::promotion::BinaryOp::Matmul;
    if (s == "matvec" || s == "matrix_vector_multiply") return pycauset::promotion::BinaryOp::MatrixVectorMultiply;
    if (s == "vecmat" || s == "vector_matrix_multiply") return pycauset::promotion::BinaryOp::VectorMatrixMultiply;
    throw std::invalid_argument("Unknown op: " + s_raw);
}

}



void bind_core(py::module_& m) {
    m.def("set_num_threads", [](size_t n) { pycauset::set_num_threads(n); }, py::arg("n"));
    m.def("get_num_threads", []() { return pycauset::ThreadPool::get_num_threads(); });
    // OpenBLAS's count (the budget, capped at the physical cores).
    m.def("_blas_threads", []() { return pycauset::blas_threads(); });
    m.def("_physical_cores", []() { return pycauset::physical_cores(); });

    // The buffer pool (BufferPool.hpp): its limit in bytes (0 turns it off) and the bytes held.
    m.def("_set_memory_pool", [](uint64_t bytes) {
        const uint64_t before = pycauset::core::pool_limit();
        pycauset::core::set_pool_limit(bytes);
        return before;
    }, py::arg("bytes"));
    m.def("_memory_pool", []() { return py::make_tuple(pycauset::core::pool_limit(), pycauset::core::pool_held()); });
    m.def("_set_memory_limit", &pycauset::core::budget::set_limit, py::arg("bytes"));
    m.def("_memory_limit", &pycauset::core::budget::limit);
    // The calling thread's placement request: files above `bytes` (0: every object; -1: none).
    m.def("_set_thread_placement", &pycauset::core::budget::set_thread_request, py::arg("bytes"));

    // Storage root for auto-created backing files (.pycauset-tmp). Public API lives in Python:
    // pycauset.set_backing_dir(...)
    m.def(
        "_set_storage_root",  // internal: pycauset.set_backing_dir keeps Python and the engine in step
        [](const std::string& path) { pycauset::set_storage_root(pycauset::path_from_utf8(path)); },
        py::arg("path"));
    // Internal: this process's live temporary backing files (set_backing_dir's warning, tests).
    // On POSIX their names are removed from the directory once mapped.
    m.def("_live_temp_files", &MemoryMapper::live_temporary_files);


    // (norm is bound in bind_math.cpp.)

    m.def("sum", [](const pycauset::VectorBase& v) {
        return pycauset_bindings::reduction_to_py(::without_gil(kEarly, [](auto& v) { return pycauset::sum(v); }, v));
    },
          py::arg("x"));
    m.def("sum", [](const pycauset::MatrixBase& mat) {
        return pycauset_bindings::reduction_to_py(
            ::without_gil(kEarly, [](auto& mat) { return pycauset::sum(mat); }, mat));
    },
          py::arg("x"));

    m.def("_reduce_axis", [](const pycauset::MatrixBase& mat, const std::string& op, int axis) -> py::object {
        const auto which = pycauset::axis_reduction_by_name(op);
        if (!which) throw std::invalid_argument("reduce_axis: unknown reduction " + op);
        auto out = ::without_gil(kEarly, [](auto& mat, auto& which, auto& axis) { return pycauset::reduce_axis(mat, which, axis); }, mat, *which, axis);
        if (!out) return py::none();
        return py::cast(std::shared_ptr<pycauset::VectorBase>(out.release()));
    }, py::arg("x").none(false), py::arg("op"), py::arg("axis"),
          "Internal: a matrix's reduction `op` along an axis (pc.sum, pc.max, ...); None for a pending product's sums.");
    m.def("_norm_axis", [](const pycauset::MatrixBase& mat, double p, int axis) {
        auto v = ::without_gil(kEarly, [](auto& mat, auto& p, auto& axis) { return pycauset::vector_norms(mat, p, axis); }, mat, p, axis);
        return std::shared_ptr<pycauset::VectorBase>(pycauset::vector_of<double>(v.size(), [&](uint64_t i) { return v[i]; }));
    }, py::arg("x").none(false), py::arg("p"), py::arg("axis"),
          "Internal: NumPy's vector p-norm of each row (axis 1) or column (axis 0), float64 (pc.norm(x, ord, axis)).");
    // Running sums and products (Scans.hpp): python/pycauset/_internal/api/reductions.py's cumsum, ...
    const auto scan_op = [](const std::string& op) {
        if (op == "cumsum") return pycauset::ScanOp::Sum;
        if (op == "cumprod") return pycauset::ScanOp::Prod;
        if (op == "nancumsum") return pycauset::ScanOp::NanSum;
        if (op == "nancumprod") return pycauset::ScanOp::NanProd;
        throw py::value_error("_scan: unknown operation " + op);
    };
    const auto scan_dtype = [](const py::object& dtype) { return dtype.is_none() ? pycauset::DataType::UNKNOWN : dtype_arg(dtype); };
    m.def("_resolve_dtype", [](const std::string& rule, const py::object& dtype) {
        namespace pr = pycauset::promotion;
        const auto d = dtype_arg(dtype);
        const pycauset::DataType r = rule == "accumulate" ? pr::resolve_accumulate(d)
                                   : rule == "real"       ? pr::resolve_real(d)
                                   : rule == "complex"    ? pr::resolve_complex(d)
                                   : rule == "int_loop"   ? pr::resolve_int_loop(d)
                                                          : throw py::value_error("_resolve_dtype: unknown rule " + rule);
        return std::string(pycauset::dtype_name(r));
    }, py::arg("rule"), py::arg("dtype"),
          "Internal: a result dtype from the one promotion table (promotion::resolve_accumulate, resolve_real, "
          "resolve_complex, resolve_int_loop), by rule name.");
    m.def("_scan", [scan_op, scan_dtype](const pycauset::MatrixBase& mat, const std::string& op, int axis, const py::object& dtype) {
        const auto o = scan_op(op);
        const auto dt = scan_dtype(dtype);
        auto out = ::without_gil(kEarly, [](auto& mat, auto& o, auto& axis, auto& dt) { return pycauset::accumulate(mat, o, axis, dt); }, mat, o, axis, dt);
        if (axis == -1) return py::cast(std::shared_ptr<pycauset::VectorBase>(pycauset::as_vector(std::move(out)).release()));
        return py::cast(std::shared_ptr<pycauset::MatrixBase>(out.release()));
    }, py::arg("x").none(false), py::arg("op"), py::arg("axis"), py::arg("dtype") = py::none(),
          "Internal: the running sum or product `op` of a matrix along axis 0, 1 or -1 (the flattening: a vector).");
    m.def("_scan", [scan_op, scan_dtype](const pycauset::VectorBase& v, const std::string& op, int, const py::object& dtype) {
        const auto o = scan_op(op);
        const auto dt = scan_dtype(dtype);
        return std::shared_ptr<pycauset::VectorBase>(
            ::without_gil(kEarly, [](auto& v, auto& o, auto& dt) { return pycauset::accumulate(v, o, dt); }, v, o, dt).release());
    }, py::arg("x").none(false), py::arg("op"), py::arg("axis"), py::arg("dtype") = py::none());
    // Whole-matrix reductions of B6 (Reductions.hpp), each for a matrix and a vector: f computes
    // without the GIL, to_py converts with it.
    const auto whole = [&](const char* name, auto f, auto to_py, const char* doc) {
        m.def(name, [f, to_py](const pycauset::MatrixBase& mat) {
            return to_py(::without_gil(kEarly, [](auto& mat, auto& f) { return f(mat); }, mat, f));
        }, py::arg("x"), doc);
        m.def(name, [f, to_py](const pycauset::VectorBase& v) {
            return to_py(::without_gil(kEarly, [](auto& v, auto& f) { return f(v); }, v, f));
        }, py::arg("x"));
    };
    const auto value_to_py = [](const pycauset::ReductionValue& r) { return pycauset_bindings::reduction_to_py(r); };
    const auto pair_to_py = [](const pycauset::Extremes& e) {
        return py::make_tuple(pycauset_bindings::reduction_to_py(e.lo), pycauset_bindings::reduction_to_py(e.hi));
    };
    whole("_prod", [](const auto& x) { return pycauset::prod(x); }, value_to_py, "Internal: the product of the elements (pc.prod).");
    whole("_nansum", [](const auto& x) { return pycauset::nansum(x); }, value_to_py, "Internal: the sum with nan as 0 (pc.nansum).");
    whole("_nansum_count", [](const auto& x) { return pycauset::nansum_count(x); },
          [](const pycauset::NanSumCount& r) { return py::make_tuple(pycauset_bindings::reduction_to_py(r.sum), r.count); },
          "Internal: (nansum, the count of elements not nan) in one pass (pc.nanmean).");
    m.def("_nansum_count_axis", [](const pycauset::MatrixBase& mat, int axis) {
        auto r = ::without_gil(kEarly, [](auto& mat, auto& axis) { return pycauset::nansum_count_axis(mat, axis); }, mat, axis);
        return py::make_tuple(std::shared_ptr<pycauset::VectorBase>(r.first.release()),
                              std::shared_ptr<pycauset::VectorBase>(r.second.release()));
    }, py::arg("x").none(false), py::arg("axis"),
          "Internal: each line's (nansum, count of elements not nan) along axis 0 or 1, in one pass (pc.nanmean).");
    whole("_nanextremes", [](const auto& x) { return pycauset::nanextremes(x); }, pair_to_py,
          "Internal: (min, max) with nan passed over (pc.nanmin / pc.nanmax).");
    whole("_sq_deviations", [](const auto& x) { return pycauset::sq_deviations(x); }, [](double s) { return py::float_(s); },
          "Internal: the sum of |x - mean|^2 (pc.var / pc.std).");
    m.def("_count", [](const pycauset::MatrixBase& mat, bool not_nan) {
        return ::without_gil(kEarly, [](auto& mat, auto& not_nan) { return pycauset::count(mat, not_nan); }, mat, not_nan);
    }, py::arg("x"), py::arg("not_nan"), "Internal: the non-zero elements (pc.count_nonzero), or those not nan.");
    m.def("_count", [](const pycauset::VectorBase& v, bool not_nan) {
        return ::without_gil(kEarly, [](auto& v, auto& not_nan) { return pycauset::count(v, not_nan); }, v, not_nan);
    }, py::arg("x"), py::arg("not_nan"));
    m.def("_arg_extreme", [](const pycauset::MatrixBase& mat, bool max) {
        return ::without_gil(kEarly, [](auto& mat, auto& max) { return pycauset::arg_extreme(mat, max); }, mat, max);
    }, py::arg("x"), py::arg("max"), "Internal: the flat position of the first largest / least element (pc.argmax / pc.argmin).");
    m.def("_arg_extreme", [](const pycauset::VectorBase& v, bool max) {
        return ::without_gil(kEarly, [](auto& v, auto& max) { return pycauset::arg_extreme(v, max); }, v, max);
    }, py::arg("x"), py::arg("max"));
    m.def("_extremes", [](const pycauset::MatrixBase& mat) {
        const auto e = ::without_gil(kEarly, [](auto& mat) { return pycauset::extremes(mat); }, mat);
        return py::make_tuple(pycauset_bindings::reduction_to_py(e.lo), pycauset_bindings::reduction_to_py(e.hi));
    }, py::arg("x"), "Internal: (min, max) of the logical values, exact (pc.min / pc.max, value_bounds).");
    m.def("_extremes", [](const pycauset::VectorBase& v) {
        const auto e = ::without_gil(kEarly, [](auto& v) { return pycauset::extremes(v); }, v);
        return py::make_tuple(pycauset_bindings::reduction_to_py(e.lo), pycauset_bindings::reduction_to_py(e.hi));
    }, py::arg("x"));

    m.def("_contains", [](const pycauset::MatrixBase& mat, bool zero) {
        return ::without_gil(kEarly, [](auto& mat, auto& zero) { return pycauset::contains(mat, zero); }, mat, zero);
    }, py::arg("x"), py::arg("zero"), "Internal: whether a logical value is zero (zero=True) or non-zero (pc.any / pc.all).");
    m.def("_contains", [](const pycauset::VectorBase& v, bool zero) {
        return ::without_gil(kEarly, [](auto& v, auto& zero) { return pycauset::contains(v, zero); }, v, zero);
    }, py::arg("x"), py::arg("zero"));

    // --- Internal / test-only helpers ---
    // The engine's BLAS: the scipy-openblas64 library it is linked against.
    m.def("_blas_info", [] {
        std::string path;
#ifdef _WIN32
        HMODULE h = nullptr;
        char buf[MAX_PATH] = {0};
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(&pycauset::scipy_openblas_get_config64_), &h) &&
            GetModuleFileNameA(h, buf, MAX_PATH))
            path = buf;
#else
        Dl_info dl{};
        if (dladdr(reinterpret_cast<void*>(&pycauset::scipy_openblas_get_config64_), &dl) && dl.dli_fname) path = dl.dli_fname;
#endif
        py::dict out;
        out["path"] = path;
        out["config"] = std::string(pycauset::openblas_get_config());
        out["threads"] = pycauset::openblas_get_num_threads();
        py::dict spin;
        for (const auto& [lib, cycles] : pycauset::blas_spin()) spin[py::str(lib)] = cycles;
        out["spin"] = spin;
        return out;
    }, "Internal: the BLAS library the engine computes with (path, OpenBLAS config, threads) and every\n"
       "OpenBLAS loaded when the engine loaded with its spin timeout in cycles (spin; 0: not found).");
    m.def("_cast", [](const pycauset::MatrixBase& a, const std::string& dtype) {
        const auto dt = dtype_arg(py::str(dtype));  // the one dtype parser
        if (dt == pycauset::DataType::BIT) throw std::invalid_argument("_cast: no cast to bool");
        return without_gil([](auto& a, auto dt) {
            return std::shared_ptr<pycauset::MatrixBase>(pycauset::convert(a, dt, pycauset::Keep::Structure).release());
        }, a, dt);
    }, py::arg("a"), py::arg("dtype"));
    m.def("_cast", [](const pycauset::VectorBase& v, const std::string& dtype) {
        const auto dt = dtype_arg(py::str(dtype));
        if (dt == pycauset::DataType::BIT) throw std::invalid_argument("_cast: no cast to bool");
        // Through the vector's row (the one conversion), back to a vector of the same orientation.
        return without_gil([](auto& v, auto dt) {
            auto row = pycauset::as_row_matrix(v);
            return std::shared_ptr<pycauset::VectorBase>(
                pycauset::as_vector(pycauset::convert(*row, dt)).release());
        }, v, dt);
    }, py::arg("a"), py::arg("dtype"));

    m.def("_row_matrix", [](const pycauset::VectorBase& v) {
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::as_row_matrix(v).release());
    }, py::arg("v"), "Internal: a vector as the 1 x n matrix of its row (its values, factor and conjugation kept).");
    // Shapes (python/pycauset/_internal/api/shapes.py): copies through the row reader (Gather.hpp).
    m.def("_ravel", watched([](const pycauset::MatrixBase& a) {
        return std::shared_ptr<pycauset::VectorBase>(pycauset::gather_flat(a).release());
    }), py::arg("a"), "Internal: a's values in C order as a new vector of its dtype (NumPy's ravel).");
    m.def("_reshape", watched([](const pycauset::MatrixBase& a, uint64_t rows, uint64_t cols) {
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::gather_reshaped(a, rows, cols).release());
    }), py::arg("a"), py::arg("rows"), py::arg("cols"), "Internal: a's values in C order as a new rows x cols dense matrix.");
    m.def("_band", watched([](const pycauset::MatrixBase& a, int64_t lo, int64_t hi) {
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::gather_band(a, lo, hi).release());
    }), py::arg("a"), py::arg("lo"), py::arg("hi"), "Internal: a's values where lo <= j - i <= hi, zero elsewhere (dense).");
    m.def("_flip", watched([](const pycauset::MatrixBase& a, bool rows, bool cols) {
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::gather_flipped(a, rows, cols).release());
    }), py::arg("a"), py::arg("rows"), py::arg("cols"), "Internal: a with its rows and / or columns reversed (dense).");
    m.def("_flip", watched([](const pycauset::VectorBase& v) {
        auto row = pycauset::as_row_matrix(v);
        return std::shared_ptr<pycauset::VectorBase>(
            pycauset::as_vector(pycauset::gather_flipped(*row, false, true)).release());
    }), py::arg("v"), "Internal: v reversed.");
    m.def("_linear_vector", [](const pycauset::VectorBase& seed, uint64_t n, bool difference) {
        return std::shared_ptr<pycauset::VectorBase>(pycauset::linear_vector(seed, n, difference).release());
    }, py::arg("seed"), py::arg("n"), py::arg("difference"),
       "Internal: n values seed[0] + i * d of seed's dtype, d = seed[1] - seed[0] (difference) or seed[1].");
    // `iter(x)` of a matrix or vector: CPython's sequence iterator over x[0], x[1], ... until IndexError,
    // so each element is read by the class's sq_item slot (fast_subscript.hpp; 582: a Python generator
    // calling x[i] made `for x in v` of 10^6 elements 1.5x slower).
    m.def("_sequence_iter", [](const py::object& x) {
        PyObject* it = PySeqIter_New(x.ptr());
        if (!it) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(it);
    }, py::arg("x"));
    m.def("_is_subview", [](const pycauset::MatrixBase& a) { return a.is_subview(); }, py::arg("a"),
          "Internal: whether a is a window of another matrix's storage.");
    m.def("_diagonal", watched([](const pycauset::MatrixBase& a, int64_t offset) {
        return std::shared_ptr<pycauset::VectorBase>(pycauset::diagonal_of(a, offset).release());
    }), py::arg("a"), py::arg("offset") = 0, "Internal: NumPy's diagonal(a, offset), a vector of a's dtype.");

    // Exposes the promotion resolver without running kernels.
    m.def(
        "_debug_resolve_promotion",
        [](const std::string& op, const std::string& a_dtype, const std::string& b_dtype) {
            auto decision = pycauset::promotion::resolve(parse_op(op), dtype_arg(py::str(a_dtype)), dtype_arg(py::str(b_dtype)));
            py::dict out;
            out["result_dtype"] = pycauset::dtype_name(decision.result_dtype);
            out["float_underpromotion"] = decision.float_underpromotion;
            out["chosen_float_dtype"] = pycauset::dtype_name(decision.chosen_float_dtype);
            return out;
        },
        py::arg("op"),
        py::arg("a_dtype"),
        py::arg("b_dtype"));

    m.def("_common_dtype", [](const std::vector<std::string>& dtypes) {
        std::vector<pycauset::promotion::Operand> list;
        for (const auto& d : dtypes) list.emplace_back(dtype_arg(py::str(d)));
        return pycauset::dtype_name(pycauset::promotion::common(list));
    }, py::arg("dtypes"), "Internal: the dtype operands of these dtypes have together (promotion::common).");

    // Lazy results on/off (LAZY.md section 10: the lazy == eager test oracle).
    m.def("_set_lazy", [](bool on) { pycauset::lazy_enabled().store(on); }, py::arg("on"));
    m.def("_get_lazy", []() { return pycauset::lazy_enabled().load(); });

    // The memory governor (core/MemoryGovernor.hpp): the RAM figures it decides with.
    py::class_<pycauset::core::MemoryGovernor>(m, "MemoryGovernor")
        .def_static("instance", &pycauset::core::MemoryGovernor::instance, py::return_value_policy::reference)
        .def("get_total_system_ram", &pycauset::core::MemoryGovernor::get_total_system_ram)
        .def("get_available_system_ram", &pycauset::core::MemoryGovernor::get_available_system_ram)
        .def("get_safety_margin", &pycauset::core::MemoryGovernor::get_safety_margin);
}
