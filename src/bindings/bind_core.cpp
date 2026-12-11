#include "pycauset/compute/cpu/Blas.hpp"
#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <dlfcn.h>
#include <unistd.h>
#endif
#include "bindings_common.hpp"
#include "element_conversion.hpp"
#include "pycauset/math/Reductions.hpp"
#include "pycauset/math/DerivedCache.hpp"
#include "pycauset/core/ScalarUtils.hpp"

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/StorageUtils.hpp"
#include "pycauset/core/TempBudget.hpp"
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/AccessCounter.hpp"
#include "pycauset/core/MemoryHints.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/core/RangeReader.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/math/LinearAlgebra.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/math/VectorOps.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <cctype>
#include <optional>
#include <string>
#include "pycauset/core/Int128.hpp"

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


namespace {
// A 128-bit integer as decimal text and back (the container's integers are 64-bit).
std::string int128_digits(pycauset::int128 v) {
    const bool neg = v < 0;
    pycauset::uint128 u = neg ? static_cast<pycauset::uint128>(-(v + 1)) + 1 : static_cast<pycauset::uint128>(v);
    std::string digits;
    do { digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(u % 10))); u /= 10; } while (u);
    if (neg) digits.insert(digits.begin(), '-');
    return digits;
}
pycauset::int128 int128_parse(const std::string& digits) {
    pycauset::uint128 v = 0;
    const bool neg = !digits.empty() && digits[0] == '-';
    for (size_t k = neg ? 1 : 0; k < digits.size(); ++k) v = v * 10 + static_cast<unsigned>(digits[k] - '0');
    return neg ? -static_cast<pycauset::int128>(v - 1) - 1 : static_cast<pycauset::int128>(v);
}
}  // namespace

void bind_core_classes(py::module_& m) {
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
    m.def("set_memory_threshold", &pycauset::set_memory_threshold, py::arg("bytes"));
    m.def("get_memory_threshold", &pycauset::get_memory_threshold);
    m.def("_set_thread_memory_threshold", &pycauset::set_thread_memory_threshold, py::arg("bytes"));

    // Storage root for auto-created backing files (.pycauset-tmp). Public API lives in Python:
    // pycauset.set_backing_dir(...)
    m.def(
        "_set_storage_root",  // internal: pycauset.set_backing_dir keeps Python and the engine in step
        [](const std::string& path) { pycauset::set_storage_root(std::filesystem::path(path)); },
        py::arg("path"));
    // Internal: this process's live temporary backing files (set_backing_dir's warning, tests).
    // On POSIX their names are removed from the directory once mapped (VERIFY 247).
    m.def("_live_temp_files", &MemoryMapper::live_temporary_files);


    // (norm is bound once, in bind_math.cpp; a second pair here was shadowed.)

    m.def("sum", [](const pycauset::VectorBase& v) {
        return pycauset_bindings::reduction_to_py(::maybe_without_gil(v.size(), {&v}, [&] { return pycauset::sum(v); }));
    },
          py::arg("x"));
    m.def("sum", [](const pycauset::MatrixBase& mat) {
        return pycauset_bindings::reduction_to_py(
            ::maybe_without_gil(mat.rows() * mat.cols(), {&mat}, [&] { return pycauset::sum(mat); }));
    },
          py::arg("x"));

    m.def("_sum_axis_float", [](const pycauset::MatrixBase& mat, int axis) -> py::object {
        auto out = ::maybe_without_gil(mat.rows() * mat.cols(), {&mat}, [&] { return pycauset::sum_axis_float(mat, axis); });
        if (!out) return py::none();
        return py::cast(std::shared_ptr<pycauset::VectorBase>(out.release()));
    }, py::arg("x").none(false), py::arg("axis"),
          "Internal: a float or complex matrix's sum along an axis (pc.sum); None where the product route reads it.");
    m.def("_sum_axis0_int", [](const pycauset::MatrixBase& mat) -> py::object {
        auto out = ::maybe_without_gil(mat.rows() * mat.cols(), {&mat}, [&] { return pycauset::sum_axis0_small_int(mat); });
        if (!out) return py::none();
        return py::cast(std::shared_ptr<pycauset::VectorBase>(out.release()));
    }, py::arg("x").none(false),
          "Internal: the column sums of a plain dense 8- to 32-bit integer matrix (pc.sum); None otherwise.");
    m.def("_extremes", [](const pycauset::MatrixBase& mat) {
        const auto e = ::maybe_without_gil(mat.rows() * mat.cols(), {&mat}, [&] { return pycauset::extremes(mat); });
        return py::make_tuple(pycauset_bindings::reduction_to_py(e.lo), pycauset_bindings::reduction_to_py(e.hi));
    }, py::arg("x"), "Internal: (min, max) of the logical values, exact (pc.min / pc.max, value_bounds).");
    m.def("_extremes", [](const pycauset::VectorBase& v) {
        const auto e = ::maybe_without_gil(v.size(), {&v}, [&] { return pycauset::extremes(v); });
        return py::make_tuple(pycauset_bindings::reduction_to_py(e.lo), pycauset_bindings::reduction_to_py(e.hi));
    }, py::arg("x"));

    // --- Internal / test-only helpers ---
    // Exposes the promotion resolver without running kernels.
    // Internal: `a` converted to `dtype` in the engine (a dense copy; the block layer casts its
    // leaves to a grid's result dtype with it).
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
        return out;
    }, "Internal: the BLAS library the engine computes with (path, OpenBLAS config, threads).");
    m.def("_cast", [](const pycauset::MatrixBase& a, const std::string& dtype) {
        const auto dt = dtype_arg(py::str(dtype));  // the one dtype parser
        if (dt == pycauset::DataType::BIT) throw std::invalid_argument("_cast: no cast to bool");
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::convert(a, dt, pycauset::Keep::Structure).release());
    }, py::arg("a"), py::arg("dtype"));
    m.def("_cast", [](const pycauset::VectorBase& v, const std::string& dtype) {
        const auto dt = dtype_arg(py::str(dtype));
        if (dt == pycauset::DataType::BIT) throw std::invalid_argument("_cast: no cast to bool");
        // Through the vector's row (the one conversion), back to a vector of the same orientation.
        auto row = pycauset::as_row_matrix(v);
        return std::shared_ptr<pycauset::VectorBase>(
            pycauset::as_vector(pycauset::convert(*row, dt), v.is_transposed()).release());
    }, py::arg("a"), py::arg("dtype"));

    m.def("_set_temp_budget_ram_fraction", [](double f) { return pycauset::core::set_temp_budget_ram_fraction(f); },
          py::arg("f"), "Internal (tests): the part of the free memory an operation's temporary-storage bound may "
          "use beside its own (default 0.5); returns the previous value.");
    m.def("_row_matrix", [](const pycauset::VectorBase& v) {
        // A transposed vector's shape is (1, n): the 1 x n matrix it is to NumPy (norm, svd, ...).
        return std::shared_ptr<pycauset::MatrixBase>(pycauset::as_row_matrix(v).release());
    }, py::arg("v"), "Internal: a vector as the 1 x n matrix of its row (its values, factor and conjugation kept).");
    m.def("_is_subview", [](const pycauset::MatrixBase& a) { return a.is_subview(); }, py::arg("a"),
          "Internal: whether a is a window of another matrix's storage.");
    m.def("_diagonal", [](const pycauset::MatrixBase& a, int64_t offset) {
        return std::shared_ptr<pycauset::VectorBase>(pycauset::diagonal_of(a, offset).release());
    }, py::arg("a"), py::arg("offset") = 0, "Internal: NumPy's diagonal(a, offset), a vector of a's dtype.");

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

    // Test-only: the governor's RAM safety margin. A huge margin makes every operation
    // "not fit in RAM": every new object is file-backed (tests/engine/test_out_of_core.py).
    m.def("_get_ram_safety_margin", []() { return pycauset::core::MemoryGovernor::instance().get_safety_margin(); });
    // Lazy results on/off (LAZY.md section 10: the lazy == eager test oracle).
    m.def("_set_lazy", [](bool on) { pycauset::lazy_enabled().store(on); }, py::arg("on"));
    m.def("_get_lazy", []() { return pycauset::lazy_enabled().load(); });
    // Derived-value cache (math/DerivedCache.hpp): counters and an off switch for tests and
    // for timing cold computations; the storage version of an object (moves on every write).
    m.def("_derived_cache_stats", []() {
        return py::make_tuple(pycauset::derived_cache::hits().load(), pycauset::derived_cache::stores().load());
    });
    m.def("_set_derived_cache", [](bool on) { pycauset::derived_cache::enabled().store(on); }, py::arg("on"));
    // With the cache off, still remember each object's value range (the integer dtype rule's
    // input): an operation timed as it runs by default from its second call on an operand.
    m.def("_keep_value_ranges", [](bool on) { pycauset::derived_cache::ranges_kept().store(on); }, py::arg("on"));
    // Saving derived values with a file (DERIVED_CACHE.md D.3): the scalar entries of the
    // object's storage as [key, kind, values...] (vector entries stay in memory), and back.
    m.def("_derived_cache_export", [](const pycauset::MatrixBase& mat) {
        py::list out;
        if (!mat.shared_mapper()) return out;
        using pycauset::ReductionValue;
        for (const auto& [key, value] : mat.require_mapper()->cache_snapshot()) {
            if (const auto* c = std::any_cast<std::complex<double>>(&value)) {
                out.append(py::make_tuple(key, "complex", c->real(), c->imag()));
            } else if (const auto* sl = std::any_cast<std::pair<std::complex<double>, double>>(&value)) {
                out.append(py::make_tuple(key, "slogdet", sl->first.real(), sl->first.imag(), sl->second));
            } else if (const auto* d = std::any_cast<double>(&value)) {
                out.append(py::make_tuple(key, "real", *d));
            } else if (const auto* i = std::any_cast<int64_t>(&value)) {
                out.append(py::make_tuple(key, "int", *i));
            } else if (const auto* r = std::any_cast<ReductionValue>(&value)) {
                out.append(py::make_tuple(key, "reduction", static_cast<int>(r->kind), int128_digits(r->i), r->r, r->c.real(), r->c.imag()));
            } else if (const auto* x = std::any_cast<pycauset::Extremes>(&value)) {
                const ReductionValue& a = x->lo;
                const ReductionValue& b = x->hi;
                out.append(py::make_tuple(key, "extremes", static_cast<int>(a.kind), int128_digits(a.i), a.r, a.c.real(),
                                          a.c.imag(), int128_digits(b.i), b.r, b.c.real(), b.c.imag()));
            }
        }
        return out;
    }, py::arg("mat"));
    m.def("_derived_cache_import", [](const pycauset::MatrixBase& mat, const py::list& entries) {
        const auto& mapper = mat.shared_mapper();
        if (!mapper) return;
        const uint64_t version = mapper->version();
        for (const auto& item : entries) {
            const py::sequence e = py::reinterpret_borrow<py::sequence>(item);
            const std::string key = e[0].cast<std::string>();
            const std::string kind = e[1].cast<std::string>();
            std::any value;
            if (kind == "complex") value = std::complex<double>(e[2].cast<double>(), e[3].cast<double>());
            else if (kind == "slogdet")
                value = std::pair<std::complex<double>, double>({e[2].cast<double>(), e[3].cast<double>()}, e[4].cast<double>());
            else if (kind == "real") value = e[2].cast<double>();
            else if (kind == "int") value = e[2].cast<int64_t>();
            else if (kind == "reduction") {
                pycauset::ReductionValue r;
                r.kind = static_cast<pycauset::ReductionValue::Kind>(e[2].cast<int>());
                r.i = int128_parse(e[3].cast<std::string>());
                r.r = e[4].cast<double>();
                r.c = {e[5].cast<double>(), e[6].cast<double>()};
                value = r;
            } else if (kind == "extremes") {
                pycauset::Extremes x;
                x.lo.kind = x.hi.kind = static_cast<pycauset::ReductionValue::Kind>(e[2].cast<int>());
                x.lo.i = int128_parse(e[3].cast<std::string>());
                x.lo.r = e[4].cast<double>();
                x.lo.c = {e[5].cast<double>(), e[6].cast<double>()};
                x.hi.i = int128_parse(e[7].cast<std::string>());
                x.hi.r = e[8].cast<double>();
                x.hi.c = {e[9].cast<double>(), e[10].cast<double>()};
                value = x;
            } else {
                throw py::value_error("derived-value entry of unknown kind: " + kind);
            }
            mapper->cache_put(key, version, std::move(value));
        }
    }, py::arg("mat"), py::arg("entries"));
    // Saving the object-valued entries (eigenvalue vectors, the inverse, eigenvector
    // matrices, factorizations) as payload sections of the container: [(key, signature,
    // [objects])], the signature naming the held form ("M", "V", "VM", "MM", "MMM", "MVM";
    // M a matrix, V a vector), each object a copy-on-write clone. And back.
    m.def("_derived_cache_export_objects", [](const pycauset::MatrixBase& mat) {
        using MP = std::shared_ptr<const pycauset::MatrixBase>;
        using VP = std::shared_ptr<const pycauset::VectorBase>;
        auto mc = [](const MP& p) {
            return py::cast(std::shared_ptr<pycauset::MatrixBase>(static_cast<pycauset::MatrixBase*>(p->clone().release())));
        };
        auto vc = [](const VP& p) {
            return py::cast(std::shared_ptr<pycauset::VectorBase>(static_cast<pycauset::VectorBase*>(p->clone().release())));
        };
        py::list out;
        if (!mat.shared_mapper()) return out;
        for (const auto& [key, value] : mat.require_mapper()->cache_snapshot()) {
            py::list objs;
            std::string sig;
            if (const auto* a = std::any_cast<MP>(&value)) {
                sig = "M"; objs.append(mc(*a));
            } else if (const auto* b = std::any_cast<VP>(&value)) {
                sig = "V"; objs.append(vc(*b));
            } else if (const auto* c = std::any_cast<std::pair<VP, MP>>(&value)) {
                sig = "VM"; objs.append(vc(c->first)); objs.append(mc(c->second));
            } else if (const auto* d = std::any_cast<std::tuple<MP, MP>>(&value)) {
                sig = "MM"; objs.append(mc(std::get<0>(*d))); objs.append(mc(std::get<1>(*d)));
            } else if (const auto* e = std::any_cast<std::tuple<MP, MP, MP>>(&value)) {
                sig = "MMM";
                objs.append(mc(std::get<0>(*e))); objs.append(mc(std::get<1>(*e))); objs.append(mc(std::get<2>(*e)));
            } else if (const auto* f = std::any_cast<std::tuple<MP, VP, MP>>(&value)) {
                sig = "MVM";
                objs.append(mc(std::get<0>(*f))); objs.append(vc(std::get<1>(*f))); objs.append(mc(std::get<2>(*f)));
            } else {
                continue;  // a scalar entry: _derived_cache_export
            }
            out.append(py::make_tuple(key, sig, objs));
        }
        return out;
    }, py::arg("mat"));
    m.def("_derived_cache_import_objects", [](const pycauset::MatrixBase& mat, const std::string& key,
                                              const std::string& sig, const py::list& objs) {
        using MP = std::shared_ptr<const pycauset::MatrixBase>;
        using VP = std::shared_ptr<const pycauset::VectorBase>;
        const auto& mapper = mat.shared_mapper();
        if (!mapper) return;
        if (objs.size() != sig.size()) throw py::value_error("derived-value objects do not match their signature " + sig);
        // Clones (copy-on-write): the entry shares no object with Python.
        auto M = [&](size_t k) {
            const auto o = objs[k].cast<std::shared_ptr<pycauset::MatrixBase>>();
            return MP(static_cast<pycauset::MatrixBase*>(o->clone().release()));
        };
        auto V = [&](size_t k) {
            const auto o = objs[k].cast<std::shared_ptr<pycauset::VectorBase>>();
            return VP(static_cast<pycauset::VectorBase*>(o->clone().release()));
        };
        std::any value;
        if (sig == "M") value = M(0);
        else if (sig == "V") value = V(0);
        else if (sig == "VM") value = std::pair<VP, MP>(V(0), M(1));
        else if (sig == "MM") value = std::tuple<MP, MP>(M(0), M(1));
        else if (sig == "MMM") value = std::tuple<MP, MP, MP>(M(0), M(1), M(2));
        else if (sig == "MVM") value = std::tuple<MP, VP, MP>(M(0), V(1), M(2));
        else throw py::value_error("derived-value objects of unknown signature: " + sig);
        mapper->cache_put(key, mapper->version(), std::move(value));
    }, py::arg("mat"), py::arg("key"), py::arg("signature"), py::arg("objects"));
    m.def("_storage_version", [](const pycauset::MatrixBase& mat) -> uint64_t {
        return mat.shared_mapper() ? mat.shared_mapper()->version() : 0;
    }, py::arg("obj"));
    m.def("_storage_version", [](const pycauset::VectorBase& vec) -> uint64_t {
        return vec.shared_mapper() ? vec.shared_mapper()->version() : 0;
    }, py::arg("obj"));

    // pc.save's payload: the storage's bytes written straight into the container at `offset`
    // (it was copied into a populated staging file first, then copied again in
    // Python: twice the disk, the payload added to RSS, ~8x np.save's time). `handle` is the
    // staging file Python has open (a file descriptor on POSIX, the OS handle on Windows): a
    // positioned write into it, so the file is opened once per save (each open of it cost ~2.5 ms
    // on Windows, four of them half of pc.save's time). Returns the number of bytes written. The
    // GIL is released during the write.
    auto write_payload = [](const std::shared_ptr<MemoryMapper>& mapper, int64_t handle, uint64_t offset) {
        if (!mapper) throw std::invalid_argument("operation on a closed matrix or vector (close() released its storage)");
        const char* data = static_cast<const char*>(mapper->get_data());
        const uint64_t size = mapper->get_data_size();
        bool ok = true;
        unsigned long err = 0;  // errno / GetLastError() of a failed write
        pycauset::core::OperationPhase phase("writing");
        released_and_watched(static_cast<double>(size) / 8.0, [&] {
            constexpr uint64_t chunk = 64ull << 20;
            const auto started = std::chrono::steady_clock::now();
            bool reported = false;
            for (uint64_t done = 0; done < size;) {
                pycauset::core::long_run_tick(std::chrono::steady_clock::now(), done, size, started, reported);  // Ctrl-C, progress
                const uint64_t want = std::min(chunk, size - done);
                const uint64_t pos = offset + done;
#ifdef _WIN32
                OVERLAPPED ov{};
                ov.Offset = static_cast<DWORD>(pos);
                ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
                DWORD wrote = 0;
                if (!WriteFile(reinterpret_cast<HANDLE>(static_cast<intptr_t>(handle)), data + done,
                               static_cast<DWORD>(want), &wrote, &ov) || wrote == 0) {
                    err = GetLastError();
                    ok = false;
                    break;
                }
#else
                const ssize_t wrote = ::pwrite(static_cast<int>(handle), data + done, want, static_cast<off_t>(pos));
                if (wrote < 0 && errno == EINTR) continue;
                if (wrote <= 0) {
                    err = wrote < 0 ? static_cast<unsigned long>(errno) : static_cast<unsigned long>(ENOSPC);
                    ok = false;
                    break;
                }
#endif
                done += static_cast<uint64_t>(wrote);
            }
            if (reported) pycauset::core::long_run_finish(started);
        });
        // NumPy's class for a failed write, with the system's reason (a full disk was a bare
        // RuntimeError "writing the payload failed": VERIFY 160); save adds the path.
        if (!ok) {
#ifdef _WIN32
            PyErr_SetFromWindowsErr(static_cast<int>(err));
#else
            errno = static_cast<int>(err);
            PyErr_SetFromErrno(PyExc_OSError);
#endif
            throw py::error_already_set();
        }
        return size;
    };
    // A 64-bit checksum of an object's storage bytes (four multiply-rotate lanes, ~GB/s): saved
    // beside derived values, checked before a load trusts them, so a payload edited outside
    // PyCauset (np.memmap r+) no longer serves the old determinant.
    auto payload_checksum = [](const std::shared_ptr<MemoryMapper>& mapper) -> uint64_t {
        if (!mapper) throw std::invalid_argument("operation on a closed matrix or vector (close() released its storage)");
        const auto* p = static_cast<const unsigned char*>(mapper->get_data());
        const uint64_t n = mapper->get_data_size();
        // `mapper` (by value) keeps the storage alive. Watched: one pass over a file can take minutes.
        pycauset::core::OperationPhase phase("checking the checksum");
        return released_and_watched(static_cast<double>(n) / 8.0, [&]() -> uint64_t {
        const auto started = std::chrono::steady_clock::now();
        bool reported = false;
        constexpr uint64_t P1 = 11400714785074694791ULL, P2 = 14029467366897019727ULL, P3 = 1609587929392839161ULL,
                           P4 = 9650029242287828579ULL, P5 = 2870177450012600261ULL;
        auto rotl = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
        auto mix = [&](uint64_t acc, uint64_t in) { return rotl(acc + in * P2, 31) * P1; };
        uint64_t v[4] = {P1 + P2, P2, 0, 0 - P1};
        uint64_t i = 0;
        for (; i + 32 <= n; i += 32) {
            if ((i & ((uint64_t{64} << 20) - 1)) == 0)
                pycauset::core::long_run_tick(std::chrono::steady_clock::now(), i, n, started, reported);
            uint64_t w[4];
            std::memcpy(w, p + i, 32);
            for (int l = 0; l < 4; ++l) v[l] = mix(v[l], w[l]);
        }
        uint64_t h = rotl(v[0], 1) + rotl(v[1], 7) + rotl(v[2], 12) + rotl(v[3], 18) + n;
        for (; i + 8 <= n; i += 8) {
            uint64_t w;
            std::memcpy(&w, p + i, 8);
            h = rotl(h ^ mix(0, w), 27) * P1 + P4;
        }
        for (; i < n; ++i) h = rotl(h ^ (p[i] * P5), 11) * P1;
        h ^= h >> 33;
        h *= P2;
        h ^= h >> 29;
        h *= P3;
        h ^= h >> 32;
        if (reported) pycauset::core::long_run_finish(started);
        return h;
        });
    };
    m.def("_payload_checksum", [payload_checksum](const pycauset::MatrixBase& mat) { return payload_checksum(mat.shared_mapper()); },
          py::arg("obj"));
    m.def("_payload_checksum", [payload_checksum](const pycauset::VectorBase& vec) { return payload_checksum(vec.shared_mapper()); },
          py::arg("obj"));

    // Bytes of storage an object maps (load checks it against the file's payload length).
    m.def("_storage_bytes", [](const pycauset::MatrixBase& mat) -> uint64_t {
        return mat.shared_mapper() ? mat.require_mapper()->get_data_size() : 0;
    }, py::arg("obj"));
    m.def("_storage_bytes", [](const pycauset::VectorBase& vec) -> uint64_t {
        return vec.shared_mapper() ? vec.require_mapper()->get_data_size() : 0;
    }, py::arg("obj"));
    m.def("_write_payload", [write_payload](const pycauset::MatrixBase& mat, int64_t handle, uint64_t offset) {
        return write_payload(mat.shared_mapper(), handle, offset);
    }, py::arg("obj"), py::arg("handle"), py::arg("offset"));
    m.def("_write_payload", [write_payload](const pycauset::VectorBase& vec, int64_t handle, uint64_t offset) {
        return write_payload(vec.shared_mapper(), handle, offset);
    }, py::arg("obj"), py::arg("handle"), py::arg("offset"));

    m.def(
        "_set_ram_safety_margin",
        [](uint64_t bytes) { pycauset::core::MemoryGovernor::instance().set_safety_margin(bytes); },
        py::arg("bytes"));
    // Write-behind (core/WriteBehind.hpp): passes so far, a pass now, the throttle flag (tests).
    m.def("_write_behind_passes", []() { return pycauset::core::write_behind_passes(); });
    m.def("_write_behind_flush_now", []() {
        GilRelease nogil;
        pycauset::core::write_behind_flush_now();
    });
    m.def("_write_behind_throttled", []() { return pycauset::core::write_behind_throttled(); });
    // Memory safety (core/MemoryGovernor.hpp read_pressure, core/WriteBehind.hpp): one reading of
    // the OS's pressure and of PyCauset's own share, with the write-behind's counters (the
    // memory-safety test samples it).
    m.def("_memory_pressure", []() {
        const auto r = pycauset::core::MemoryGovernor::instance().read_pressure();
        const auto w = pycauset::core::write_behind_stats();
        py::dict d;
        d["level"] = static_cast<int>(r.level);
        d["total"] = r.total;
        d["available"] = r.available;
        d["floor"] = r.floor;
        d["system_dirty"] = r.system_dirty;
        d["stall"] = r.stall;
        d["full_stall"] = r.full_stall;
        d["os_low"] = r.os_low;
        d["process_private"] = r.process_private;
        d["pending"] = w.pending;
        d["budget"] = w.budget;
        d["max_pending"] = w.max_pending;
        d["pauses"] = w.pauses;
        d["budget_waits"] = w.budget_waits;
        d["passes"] = w.passes;
        d["throttled"] = w.throttled;
        d["write_speed"] = w.write_speed;
        d["resident"] = pycauset::core::resident_bytes();
        return d;
    }, "Internal (memory safety): the OS's memory pressure and PyCauset's share, as a dict.");
    m.def("_reset_write_behind_stats", []() { pycauset::core::reset_write_behind_stats(); });
    m.def("_set_pressure_override", [](int level) { pycauset::core::MemoryGovernor::instance().set_pressure_override(level); },
          py::arg("level"), "Internal (tests): every pressure reading reports `level` (0-2); -1: the OS decides.");
    m.def("_set_write_budget", [](uint64_t bytes) { pycauset::core::set_write_budget_override(bytes); },
          py::arg("bytes"), "Internal (tests): a fixed dirty-data budget in bytes; 0: the measured one.");
    m.def("_set_io_hints", [](bool write_behind, bool read_ahead, bool resident) {
              pycauset::core::set_io_hints(write_behind, read_ahead, resident);
          },
          py::arg("write_behind"), py::arg("read_ahead"), py::arg("resident") = true,
          "Internal (measurements): write-behind passes / read-ahead hints / resident parts on or off.");
    m.def("_resident_bytes", []() { return pycauset::core::resident_bytes(); },
          "Internal (diagnostics): the bytes file-backed storage keeps resident in total.");
    m.def("_set_explicit_reads", [](int mode, uint64_t min_bytes) {
              if (mode < 0 || mode > 2) throw py::value_error("_set_explicit_reads: mode is 0 (off), 1 (auto) or 2 (always)");
              pycauset::core::set_explicit_reads(static_cast<pycauset::core::ExplicitReads>(mode), min_bytes);
          },
          py::arg("mode"), py::arg("min_bytes") = uint64_t{64} << 20,
          "Internal (tests, measurements): explicit reads off (0), automatic (1, the default) or for every "
          "file with a read handle (2); files of at least min_bytes get a read handle when mapped.");
    m.def("_explicit_reads", []() {
              return py::make_tuple(static_cast<int>(pycauset::core::explicit_reads_mode()),
                                    pycauset::core::explicit_read_min_bytes());
          },
          "Internal: the explicit-read (mode, min_bytes).");
    m.def("_explicit_reads_issued", []() { return pycauset::core::explicit_reads_issued(); },
          "Internal (tests): explicit reads issued so far in the process.");

    m.def("_debug_last_kernel_trace", []() { return pycauset::debug_trace::get_last(); });
    m.def("_debug_clear_kernel_trace", []() { pycauset::debug_trace::clear(); });
    m.def("_debug_kernel_log_start", []() { pycauset::debug_trace::start_log(); });
    m.def("_debug_kernel_log_stop", []() { return pycauset::debug_trace::stop_log(); });
    // The IO trace's per-call work in one call (in Python it cost ~2.6 us per
    // traced call): on this thread's outermost traced call, start the kernel log and return each
    // operand's facts (shape, dtype name, backing file or ":pending:"; None for a non-PyCauset
    // operand, which Python describes); a nested call returns None and logs nothing.
    static thread_local int trace_depth = 0;
    m.def("_trace_open", [](const py::sequence& operands) -> py::object {
        if (trace_depth) return py::none();
        py::list facts(operands.size());
        for (size_t i = 0; i < operands.size(); ++i) {
            const py::handle o = operands[i];
            if (py::isinstance<pycauset::MatrixBase>(o)) {
                const auto& m = o.cast<const pycauset::MatrixBase&>();
                const auto mp = m.shared_mapper();
                facts[i] = py::make_tuple(py::make_tuple(m.rows(), m.cols()),
                                          pycauset::dtype_name(m.get_data_type()),
                                          (mp && mp->is_pending()) ? std::string(":pending:") : m.get_backing_file());
            } else if (py::isinstance<pycauset::VectorBase>(o)) {
                const auto& v = o.cast<const pycauset::VectorBase&>();
                facts[i] = py::make_tuple(v.is_transposed() ? py::make_tuple(1, v.size()) : py::make_tuple(v.size()),
                                          pycauset::dtype_name(v.get_data_type()), v.get_backing_file());
            } else {
                facts[i] = py::none();
            }
        }
        trace_depth = 1;
        pycauset::debug_trace::start_log();
        return facts;
    }, py::arg("operands"));
    m.def("_trace_close", []() {
        trace_depth = 0;
        return pycauset::debug_trace::stop_log();
    });
    // Virtual per-element accessor counter (operation atlas): start resets and enables,
    // stop disables and returns the count since start.
    m.def("_debug_access_count_start", []() {
        pycauset::access_counter::g_count.store(0);
        pycauset::access_counter::g_enabled.store(true);
    });
    m.def("_debug_access_count_stop", []() {
        pycauset::access_counter::g_enabled.store(false);
        return pycauset::access_counter::g_count.load();
    });

    // --- Lookahead protocol / IO accelerator ---
    py::enum_<pycauset::core::AccessPattern>(m, "AccessPattern")
        .value("Sequential", pycauset::core::AccessPattern::Sequential)
        .value("Reverse", pycauset::core::AccessPattern::Reverse)
        .value("Strided", pycauset::core::AccessPattern::Strided)
        .value("Random", pycauset::core::AccessPattern::Random)
        .value("Once", pycauset::core::AccessPattern::Once);

    py::class_<pycauset::core::MemoryHint>(m, "MemoryHint")
        .def(py::init<>())
        .def_readwrite("pattern", &pycauset::core::MemoryHint::pattern)
        .def_readwrite("start_offset", &pycauset::core::MemoryHint::start_offset)
        .def_readwrite("length", &pycauset::core::MemoryHint::length)
        .def_readwrite("stride_bytes", &pycauset::core::MemoryHint::stride_bytes)
        .def_readwrite("block_bytes", &pycauset::core::MemoryHint::block_bytes)
        .def_static("sequential", &pycauset::core::MemoryHint::sequential, py::arg("start"), py::arg("len"))
        .def_static(
            "strided",
            &pycauset::core::MemoryHint::strided,
            py::arg("start"),
            py::arg("len"),
            py::arg("stride"),
            py::arg("block"));


    m.def("_debug_last_io_trace", []() { return pycauset::debug_trace::get_last_io(); });
    m.def("_debug_clear_io_trace", []() { pycauset::debug_trace::clear_io(); });
}
