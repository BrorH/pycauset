#pragma once
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include <optional>
#include <string>
#include <string_view>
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

void bind_core(py::module_& m);
void bind_persistence(py::module_& m);
void bind_diagnostics(py::module_& m);
void bind_matrix_classes(py::module_& m);
void bind_block_matrix(py::module_& m);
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
#include "pycauset/core/DTypeDispatch.hpp"

namespace pycauset_bindings {

// An operation the engine names by NumPy's name for it (a ufunc reached as np.<name>(M), a function
// the Python layer passes by name): the label the Python layer gives the same function
// (operation_names.label: underscores are spaces), so an operation has one name at the call
// boundary and one row in core/Operators.inc (np.floor_divide(M, 2) reported "floor_divide" beside
// pc.floor_divide's "floor divide").
class OperationNamedAsNumpy {
public:
    explicit OperationNamedAsNumpy(std::string_view numpy_name) : label_(numpy_name), name_(spaced(label_)) {}

private:
    static const char* spaced(std::string& s) {
        std::replace(s.begin(), s.end(), '_', ' ');
        return s.c_str();
    }
    std::string label_;  // (before name_: the engine holds a pointer to it while the operation runs)
    pycauset::core::OperationName name_;
};

// The Python class of an object is its structure's base class (the tag names it: ClassQuestions.hpp).
template <typename Base, typename Obj>
inline const void* as_structure(const Obj* src, const std::type_info*& type) {
    type = &typeid(Base);
    return static_cast<const void*>(&pycauset::cls::expect<Base>(*src));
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
        case S::BLOCK: return as_structure<pycauset::BlockMatrix>(src, type);
        default: throw std::logic_error("a matrix of a vector structure");
    }
}

inline const void* structure_class_of(const pycauset::VectorBase* src, const std::type_info*& type) {
    if (src == nullptr) {
        type = nullptr;
        return nullptr;
    }
    return as_structure<pycauset::DenseVectorBase>(src, type);
}

// A warning of class `category` (pycauset._internal.warnings) from engine work: at once on a
// Python thread, else at the end of the operation (bind_order.cpp). `may_raise`: an error filter
// raises here (to stop the work); otherwise it is reported as unraisable.
void notice(std::string text, const char* category, bool may_raise);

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

// Whether a Python object is a pycauset matrix / vector: its type is the registered class or a
// subclass of it (PyObject_TypeCheck; an object that only claims the class through __class__ is
// not one). py::isinstance<T> found the class by its C++ type on every call (0.3 us of A[idx]);
// here it is looked up once (bind_core.cpp).
bool is_matrix_object(py::handle obj);
bool is_vector_object(py::handle obj);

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
// (Each release is counted, g_gil_releases, for the GIL audit's small-call side.)
extern std::atomic<uint64_t> g_gil_releases;
class GilRelease {
public:
    GilRelease() : state_(PyEval_SaveThread()) { g_gil_releases.fetch_add(1, std::memory_order_relaxed); }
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
// From kGilFreeElements elements on, the cheap entries (element-wise operations, scalar
// operations, reductions: Release::Early) let the GIL go too: releasing and pinning cost about
// as much as `a + b` of a small matrix. Same values either way; their loops are ParallelFor's,
// which poll Ctrl-C and draw progress themselves (long_run_tick) below the watch threshold.
// Work::Cubic sizes a call by its work instead (bug catalog 681): each operand counts rows x cols x
// min(rows, cols), the order of a factorization's or a product's work. Counted by elements, eig of
// 500 x 500 (0.2 s) kept the GIL, and det / inv / svd below 512 x 512 ran one Python thread at a time.
// Such calls take their turn on the BLAS budget (BlasTurn) once the GIL is let go.
inline constexpr uint64_t kGilFreeElements = 1u << 14;
enum class Release { Watched, Early };
enum class Work { Elements, Cubic };

template <typename F>
auto without_gil_over(double elements, const PersistentObject* const* operands, size_t count, Release from, F&& f,
                      bool sized_by_operands = true, Work work = Work::Elements, bool blas = true) {
    std::vector<std::shared_ptr<MemoryMapper>> pins;
    pins.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const PersistentObject* o = operands[i];
        if (o == nullptr) continue;
        pins.push_back(o->shared_mapper());
        if (!sized_by_operands) continue;
        const double r = static_cast<double>(o->get_rows()), c = static_cast<double>(o->get_cols());
        elements += work == Work::Cubic ? r * c * std::min(r, c) : r * c;
    }
    const double watch_from = pycauset::core::watch_from_elements();
    if (elements < (from == Release::Early ? std::min(watch_from, static_cast<double>(kGilFreeElements)) : watch_from))
        return f();
    GilRelease release;
    std::optional<pycauset::BlasTurn> turn;  // (after release: waited for with the GIL let go)
    if (work == Work::Cubic && blas) turn.emplace(elements);
    if (elements < watch_from) return f();
    using R = decltype(f());
    if constexpr (std::is_void_v<R>) {
        pycauset::core::run_watched([&] { f(); });
    } else {
        std::optional<R> out;
        pycauset::core::run_watched([&] { out.emplace(f()); });
        return std::move(*out);
    }
}

// The one adapter, in four forms: over engine objects (pinned and sized by their elements, or by
// their work: Work::Cubic), over
// work given by its size alone (no operands to pin), or over engine objects pinned but sized by the
// work (a selection of a few elements of a large matrix: C[[1, 2]] keeps the GIL). `watched(...)` below is the same for a
// binding whose whole body is engine work.
template <typename F>
auto without_gil(std::initializer_list<const PersistentObject*> operands, F&& f, Release from = Release::Watched) {
    return without_gil_over(0.0, operands.begin(), operands.size(), from, std::forward<F>(f));
}

// blas = false: a call sized by its work that never calls BLAS (an integer or bit product) takes no turn.
template <typename F>
auto without_gil(Work work, std::initializer_list<const PersistentObject*> operands, F&& f, bool blas = true) {
    return without_gil_over(0.0, operands.begin(), operands.size(), Release::Watched, std::forward<F>(f), true, work,
                            blas);
}

template <typename F>
auto without_gil(double elements, F&& f, Release from = Release::Watched) {
    return without_gil_over(elements, nullptr, 0, from, std::forward<F>(f));
}

template <typename F>
auto without_gil(double elements, std::initializer_list<const PersistentObject*> pinned, F&& f, Release from = Release::Watched) {
    return without_gil_over(elements, pinned.begin(), pinned.size(), from, std::forward<F>(f), false);
}

// A binding that keeps the GIL over engine work by rule (a write: another thread could otherwise
// take a view of the storage being written and see part of the write, Bindings & Dispatch.md):
// the GIL audit leaves its work out while one lives on the thread (bindings.cpp).
extern thread_local int t_gil_kept;
struct GilKept {
    GilKept() { ++t_gil_kept; }
    ~GilKept() { --t_gil_kept; }
    GilKept(const GilKept&) = delete;
    GilKept& operator=(const GilKept&) = delete;
};

// One adapter for a binding whose body is engine work on its arguments (bug catalog 632):
// `m.def("outer", watched([](const VectorBase& a, const VectorBase& b) { ... }))`. Its engine-object
// arguments (PersistentObject's family, by reference or shared_ptr) are pinned and sized, and the
// body runs as without_gil's: the GIL released and the call watched (Ctrl-C, the progress line)
// from core::watch_from_elements() elements on. A body that takes a Python object does not compile
// (it would touch Python without the GIL): convert the object first, as the binding's own wrapper.
// Bindings that each decided for themselves left ~10 entries holding the GIL over seconds of work
// (round 14's gil.py; the audit test, tests/engine/test_gil_audit.py, finds the next one).
namespace detail {
template <class T>
constexpr bool is_python_arg_v = std::is_base_of_v<py::handle, std::decay_t<T>>;
template <class T>
struct is_shared_ptr : std::false_type {};
template <class T>
struct is_shared_ptr<std::shared_ptr<T>> : std::true_type {};
template <class T>
const PersistentObject* engine_operand(const T& x) {
    using D = std::decay_t<T>;
    if constexpr (std::is_base_of_v<PersistentObject, D>) {
        return &x;
    } else if constexpr (is_shared_ptr<D>::value) {
        if constexpr (std::is_base_of_v<PersistentObject, typename D::element_type>) return x.get();
        else return nullptr;
    } else {
        return nullptr;
    }
}
template <class F, class R, class... Args>
auto watched_call(F f, R (F::*)(Args...) const) {
    static_assert(!(is_python_arg_v<Args> || ...),
                  "watched(): the body takes a Python object, which it may not touch without the GIL");
    return [f](Args... args) -> R {
        const PersistentObject* operands[] = {engine_operand(args)..., nullptr};
        return without_gil_over(0.0, operands, sizeof...(Args), Release::Watched, [&]() -> R { return f(std::forward<Args>(args)...); });
    };
}
}  // namespace detail

template <class F>
auto watched(F f) {
    return detail::watched_call(std::move(f), &F::operator());
}

// A dimension argument: NumPy's ValueError for a negative one (uint64_t parameters gave pybind's
// "incompatible function arguments" TypeError).
inline uint64_t dim_arg(int64_t n) {
    if (n < 0) throw py::value_error("negative dimensions are not allowed");
    return static_cast<uint64_t>(n);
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
