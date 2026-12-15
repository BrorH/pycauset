#pragma once
#include "pycauset/core/LongRun.hpp"
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/gil_safe_call_once.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <thread>
#include <utility>

namespace py = pybind11;

// pybind11's own types have hidden visibility on GCC / Clang; a struct holding them must too.
#if defined(__GNUC__) && !defined(_WIN32)
#define PYCAUSET_BINDINGS_HIDDEN __attribute__((visibility("hidden")))
#else
#define PYCAUSET_BINDINGS_HIDDEN
#endif

void bind_core_classes(py::module_& m);
void bind_matrix_classes(py::module_& m);
void bind_vector_classes(py::module_& m);
void bind_math_ops(py::module_& m);
void bind_causet_classes(py::module_& m);
void bind_order(py::module_& m);

// ---------------------------------------------------------------------------
// One Python class per structure.
//
// pybind11 normally exposes an object under its most-derived C++ type
// (DenseMatrix<int8_t>, TriangularMatrix<bool>, ...). Python instead registers one class per
// *structure* (DenseMatrix, TriangularMatrix, ...; see bind_matrix.cpp), bound to the
// structure bases in MatrixBase.hpp / SymmetricMatrix.hpp / VectorBase.hpp. This hook maps
// every object, whatever static type a binding returns, to its structure class using its
// Structure tag. That makes "a result arrives as a bare MatrixBase" impossible:
// every instantiation of every dtype has a class.
//
// It must be visible in every translation unit that converts matrices or vectors to Python,
// which is why it lives in this header.
// ---------------------------------------------------------------------------
#include <typeinfo>
#include <type_traits>

#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularMatrix.hpp"
#include "pycauset/matrix/SymmetricMatrix.hpp"
#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/vector/UnitVector.hpp"
#include "pycauset/core/DTypeDispatch.hpp"

namespace pycauset_bindings {

template <typename Base, typename Obj>
inline const void* as_structure(const Obj* src, const std::type_info*& type) {
    if (const auto* b = dynamic_cast<const Base*>(src)) {
        type = &typeid(Base);
        return static_cast<const void*>(b);
    }
    type = &typeid(*src);  // not expected: fall back to the dynamic type
    return dynamic_cast<const void*>(src);
}

inline const void* structure_class_of(const pycauset::MatrixBase* src, const std::type_info*& type) {
    using S = pycauset::Structure;
    if (src == nullptr) {
        type = nullptr;
        return nullptr;
    }
    switch (src->get_structure()) {
        case S::DENSE: return as_structure<pycauset::DenseMatrixBase>(src, type);
        case S::TRIANGULAR: return as_structure<pycauset::TriangularMatrixBase>(src, type);
        case S::DIAGONAL: return as_structure<pycauset::DiagonalMatrixBase>(src, type);
        case S::IDENTITY: return as_structure<pycauset::IdentityMatrixBase>(src, type);
        case S::SYMMETRIC: return as_structure<pycauset::SymmetricMatrixBase>(src, type);
        case S::ANTISYMMETRIC: return as_structure<pycauset::AntiSymmetricMatrixBase>(src, type);
        case S::HERMITIAN: return as_structure<pycauset::HermitianMatrixBase>(src, type);
        case S::SKEW_HERMITIAN: return as_structure<pycauset::SkewHermitianMatrixBase>(src, type);
        default:
            type = &typeid(*src);
            return dynamic_cast<const void*>(src);
    }
}

inline const void* structure_class_of(const pycauset::VectorBase* src, const std::type_info*& type) {
    using S = pycauset::Structure;
    if (src == nullptr) {
        type = nullptr;
        return nullptr;
    }
    if (src->get_structure() == S::UNIT_VECTOR) return as_structure<pycauset::UnitVector>(src, type);
    return as_structure<pycauset::DenseVectorBase>(src, type);
}

// NumPy export of any matrix (every class, dtype, view): bind_matrix.cpp.
py::object export_matrix_numpy(const pycauset::MatrixBase& m);

}  // namespace pycauset_bindings

namespace pybind11 {

template <typename itype>
struct polymorphic_type_hook<itype, detail::enable_if_t<std::is_base_of<pycauset::MatrixBase, itype>::value>> {
    static const void* get(const itype* src, const std::type_info*& type) {
        return pycauset_bindings::structure_class_of(static_cast<const pycauset::MatrixBase*>(src), type);
    }
};

template <typename itype>
struct polymorphic_type_hook<itype, detail::enable_if_t<std::is_base_of<pycauset::VectorBase, itype>::value>> {
    static const void* get(const itype* src, const std::type_info*& type) {
        return pycauset_bindings::structure_class_of(static_cast<const pycauset::VectorBase*>(src), type);
    }
};

}  // namespace pybind11

// A Python object looked up once, GIL-safely: a function-local static initialised under the C++
// guard deadlocked when two threads first used it (one holds the guard and waits for the GIL in
// the import, the other holds the GIL and waits for the guard). The object is
// never destroyed, so nothing is released after the interpreter finalizes.
#define PYCAUSET_PY_ONCE(expr)                                                                   \
    ([]() -> const py::object& {                                                                 \
        PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<py::object> storage_;         \
        return storage_.call_once_and_store_result([]() -> py::object { return (expr); }).get_stored(); \
    }())

// PYCAUSET_PY_ONCE gives a reference to a never-destroyed object; hold it as a py::handle (a
// `const py::object&` bound to it reads to GCC 13 as a dangling temporary).

// Whether a Python object is a pycauset matrix / vector (an instance of the registered class or
// of a subclass). py::isinstance<T> finds the registered class by its type name on every call
// (0.3 us of A[idx]); here the class is looked up once and the test is the type's.
inline bool is_matrix_object(py::handle obj) {
    const py::handle type = PYCAUSET_PY_ONCE(
        py::reinterpret_borrow<py::object>(py::detail::get_type_handle(typeid(pycauset::MatrixBase), true)));
    return PyObject_TypeCheck(obj.ptr(), reinterpret_cast<PyTypeObject*>(type.ptr())) != 0;
}
inline bool is_vector_object(py::handle obj) {
    const py::handle type = PYCAUSET_PY_ONCE(
        py::reinterpret_borrow<py::object>(py::detail::get_type_handle(typeid(pycauset::VectorBase), true)));
    return PyObject_TypeCheck(obj.ptr(), reinterpret_cast<PyTypeObject*>(type.ptr())) != 0;
}

// The main thread's id (set when the module loads): the thread that finalizes the interpreter.
inline std::atomic<unsigned long> g_main_thread_ident{0};

// Whether this thread must not take the GIL back: the interpreter is finalizing and this is not
// the thread finalizing it. Python ends such a thread with pthread_exit when it takes the GIL
// (before 3.14), and on Linux that unwinds the stack like an exception: through a destructor
// (noexcept) it called std::terminate, "terminate called without an active exception", and the
// process aborted at exit (CI, test_the_interpreter_exits_while_daemon_threads_are_in_blas).
inline bool must_not_retake_gil() {
#if PY_VERSION_HEX >= 0x030D0000
    const bool finalizing = Py_IsFinalizing() != 0;
#else
    const bool finalizing = _Py_IsFinalizing() != 0;
#endif
    return finalizing && PyThread_get_thread_ident() != g_main_thread_ident.load();
}

// The GIL released for an engine call, taken back after; a thread that must not take it back
// (must_not_retake_gil) is parked instead, as Python 3.14 does, and the process's exit ends it.
// A thread already waiting for the GIL when finalization starts is still ended inside
// PyEval_RestoreThread: the destructor lets that unwinding through (noexcept(false); pybind11's
// dispatcher rethrows it), where a noexcept one stopped it with std::terminate (the check alone
// left the CI failure as it was).
class GilRelease {
public:
    GilRelease() : state_(PyEval_SaveThread()) {}
    ~GilRelease() noexcept(false) {
        if (must_not_retake_gil())
            for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
        PyEval_RestoreThread(state_);
    }
    GilRelease(const GilRelease&) = delete;
    GilRelease& operator=(const GilRelease&) = delete;

private:
    PyThreadState* state_;
};

// Runs an engine computation with the GIL released, so other Python threads run meanwhile.
// Below core::watch_from_elements() operand elements (2^18) the GIL stays held: a call of
// microseconds that releases and retakes it starves every other Python thread waiting for it.
// CPython's waiter asks the holder to drop the GIL only after an interval with no hand-off, and
// a release and retake counts as one, so a thread looping over small calls kept the GIL for
// seconds (a 0.6 ms gather on another thread took up to 0.7 s; on CI's runner over 4 minutes:
// test_fancy_indexing's concurrent-threads test).
// The operands' storage is pinned first (shared_mapper() by value), so a
// close() from another thread cannot free memory the kernel reads; the threading
// rule still holds (do not close or write an object another thread computes with). Nothing in
// `f` may touch Python: warnings are emitted before, exceptions propagate after the GIL is back.
// From core::watch_from_elements() operand elements on (2^18: calls of milliseconds and more)
// the call runs watched (core::run_watched, on this thread: Ctrl-C and the progress line, named by
// the outermost OperationName on this thread's stack: the Python layer's or the operator's).
template <typename F>
auto without_gil_sized(double elements, std::initializer_list<const PersistentObject*> operands, F&& f) {
    std::vector<std::shared_ptr<MemoryMapper>> pins;
    pins.reserve(operands.size());
    for (const auto* o : operands) {
        pins.push_back(o->shared_mapper());
        elements += static_cast<double>(o->get_rows()) * static_cast<double>(o->get_cols());
    }
    if (elements < pycauset::core::watch_from_elements()) return f();
    GilRelease release;
    using R = decltype(f());
    if constexpr (std::is_void_v<R>) {
        pycauset::core::run_watched([&] { f(); });
    } else {
        std::optional<R> out;
        pycauset::core::run_watched([&] { out.emplace(f()); });
        return std::move(*out);
    }
}

template <typename F>
auto without_gil(std::initializer_list<const PersistentObject*> operands, F&& f) {
    return without_gil_sized(0.0, operands, std::forward<F>(f));
}

// The same for work given by its size alone (no operands to pin).
template <typename F>
auto released_and_watched(double elements, F&& f) {
    if (elements < pycauset::core::watch_from_elements()) return f();
    GilRelease release;
    using R = decltype(f());
    if constexpr (std::is_void_v<R>) {
        pycauset::core::run_watched([&] { f(); });
    } else {
        std::optional<R> out;
        pycauset::core::run_watched([&] { out.emplace(f()); });
        return std::move(*out);
    }
}

// The same for element-wise operations, scalar operations and reductions, which are fast: the
// GIL is released only from kGilFreeElements elements on (releasing and pinning cost about as
// much as `a + b` of a small matrix). Same values either way. Not watched: their loops are
// ParallelFor's, which poll Ctrl-C and draw progress themselves (long_run_tick).
inline constexpr uint64_t kGilFreeElements = 1u << 14;
template <typename F>
auto maybe_without_gil(uint64_t elements, std::initializer_list<const PersistentObject*> operands, F&& f) {
    if (elements < kGilFreeElements) return f();
    std::vector<std::shared_ptr<MemoryMapper>> pins;
    pins.reserve(operands.size());
    for (const auto* o : operands) pins.push_back(o->shared_mapper());
    GilRelease release;
    return f();
}

// A dimension argument: NumPy's ValueError for a negative one (uint64_t parameters gave pybind's
// "incompatible function arguments" TypeError).
inline uint64_t dim_arg(int64_t n) {
    if (n < 0) throw py::value_error("negative dimensions are not allowed");
    return static_cast<uint64_t>(n);
}

// An element index along an axis of length `dim`: negative counts from the end, as A[i, j].
inline uint64_t index_arg(int64_t i, uint64_t dim) {
    if (i < 0) i += static_cast<int64_t>(dim);
    if (i < 0 || static_cast<uint64_t>(i) >= dim) throw py::index_error("index out of bounds");
    return static_cast<uint64_t>(i);
}

// An index given as any Python integer (2**64 too: IndexError, not a signature dump).
inline uint64_t index_arg(const py::handle& i, uint64_t dim) {
    if (py::isinstance<py::bool_>(i) || !PyIndex_Check(i.ptr())) throw py::type_error("an index must be an integer");
    const py::object k = py::reinterpret_steal<py::object>(PyNumber_Index(i.ptr()));
    if (!k) throw py::error_already_set();
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(k.ptr(), &overflow);
    if (overflow != 0) throw py::index_error("index out of bounds");
    return index_arg(static_cast<int64_t>(v), dim);
}

// A user's dtype argument (a name, a NumPy code, np.float32, np.dtype(...), int, ...) through
// the one parser, pycauset._internal.dtypes.normalize_dtype (the native
// constructors had their own table: pc.DenseMatrix(2, dtype="bit") raised, pc.zeros accepted
// it).
inline pycauset::DataType dtype_arg(const py::handle& dtype) {
    const py::handle normalize = PYCAUSET_PY_ONCE(py::module_::import("pycauset._internal.dtypes").attr("normalize_dtype"));
    const py::handle np = PYCAUSET_PY_ONCE(py::module_::import("numpy"));
    py::object name = normalize(dtype, py::arg("np_module") = np);
    if (name.is_none()) throw py::type_error("unsupported dtype: " + py::repr(dtype).cast<std::string>());
    return pycauset::parse_dtype_name(name.cast<std::string>());
}
