#pragma once
#include "pycauset/core/LazyRecipe.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/ScalarUtils.hpp"
#include <optional>
#include <string>
#include <string_view>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/gil_safe_call_once.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <tuple>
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

// Runs an engine computation with the GIL released, so other Python threads run meanwhile:
//
//     without_gil(kEarly, [](auto& m, int axis) { return pycauset::sum(m, axis); }, mat, axis)
//
// A call works on its operands as they were when it started. Once the GIL is let go, another Python
// thread may write a matrix the call reads: the write copies the storage and puts the copy into that
// object, and the call, asking the object for its storage again, read memory just freed (catalog
// 865, 866). So the body gets each engine object among the arguments (PersistentObject's family, by
// reference or as a pointer that may be null) as a view of it taken here with the GIL held:
// clone(), O(1), the storage shared, so a write or close() elsewhere never reaches it. One object
// given twice is one view (A @ A is recognised by its address). A call that keeps the GIL reads the
// objects themselves, unless one is a lazy result not computed yet: computing it lets the GIL go
// (MemoryMapper::set_runner).
// The compiler holds the rule: the body captures nothing, so all it works on is an argument, and an
// argument that hides an engine object or Python from the adapter (a smart pointer, a lambda with
// captures, a Python object) does not compile. The views are const: a write into an object Python can
// see keeps the GIL (GilKept below); one into a new object the binding made goes through own(x).
// Nothing in the body may touch Python: warnings are emitted before, exceptions propagate after the
// GIL is back.
//
// Below core::watch_from_elements() operand elements (2^18) the GIL stays held: a call of
// microseconds that releases and retakes it starves every other Python thread waiting for it.
// CPython's waiter asks the holder to drop the GIL only after an interval with no hand-off, and
// a release and retake counts as one, so a thread looping over small calls kept the GIL for
// seconds (a 0.6 ms gather on another thread took up to 0.7 s; on CI's runner over 4 minutes:
// test_fancy_indexing's concurrent-threads test).
// From core::watch_from_elements() operand elements on (2^18: calls of milliseconds and more)
// the call runs watched (core::run_watched, on this thread: Ctrl-C and the progress line, named by
// the outermost OperationName on this thread's stack: the Python layer's or the operator's).
// How a call is sized, and from which size it lets the GIL go, is its GilPolicy:
//  - elements: the work's size where the operands' elements are not it (a selection of a few elements
//    of a large matrix, C[[1, 2]], keeps the GIL; work with no engine operand); sized(x).
//  - Release::Early (kEarly): from kGilFreeElements elements on, the cheap entries (element-wise
//    operations, scalar operations, reductions) let the GIL go too: releasing cost about as much as
//    `a + b` of a small matrix. Same values either way; their loops are ParallelFor's, which poll
//    Ctrl-C and draw progress themselves (core::LoopProgress) below the watch threshold.
//  - Work::Cubic (kCubic): sized by its work instead (bug catalog 681): each operand counts rows x
//    cols x min(rows, cols), the order of a factorization's or a product's work. Counted by elements,
//    eig of 500 x 500 (0.2 s) kept the GIL, and det / inv / svd below 512 x 512 ran one Python thread
//    at a time. Such calls take their turn on the BLAS budget (BlasTurn) once the GIL is let go, unless
//    blas is false: a call that never calls BLAS (an integer or bit product).
inline constexpr uint64_t kGilFreeElements = 1u << 14;
enum class Release { Watched, Early };
enum class Work { Elements, Cubic };
struct GilPolicy {
    Release from = Release::Watched;
    Work work = Work::Elements;
    bool blas = true;
    std::optional<double> elements = std::nullopt;
};
inline constexpr GilPolicy kEarly{Release::Early};
inline constexpr GilPolicy kCubic{Release::Watched, Work::Cubic};
inline GilPolicy sized(double elements) { return {Release::Watched, Work::Elements, true, elements}; }

// An engine object the binding itself made and no other thread has seen: the body may write it
// (`own(section)`, read as `*section` there). Never an argument of the Python call.
template <class T>
class Own {
public:
    explicit Own(T& x) : x_(&x) {}
    T& operator*() const { return *x_; }
    T* operator->() const { return x_; }

private:
    T* x_;
};
template <class T>
Own<T> own(T& x) { return Own<T>(x); }

namespace detail {
template <class T>
inline constexpr bool is_engine_v = std::is_base_of_v<PersistentObject, std::remove_cv_t<T>>;
template <class T>
inline constexpr bool is_engine_ptr_v = std::is_pointer_v<T> && is_engine_v<std::remove_pointer_t<T>>;
// What the adapter could not see an engine object or Python in.
template <class T>
constexpr bool hides_an_object() {
    if constexpr (std::is_base_of_v<py::handle, T>) return true;
    else if constexpr (requires { typename T::element_type; }) return is_engine_v<typename T::element_type>;
    else if constexpr (requires { &T::operator(); }) return !std::is_empty_v<T>;
    else return false;
}

static_assert(hides_an_object<std::shared_ptr<pycauset::MatrixBase>>() && hides_an_object<std::unique_ptr<pycauset::VectorBase>>() &&
              hides_an_object<py::object>() && !hides_an_object<pycauset::MatrixBase>());

// An argument's rows and columns as the call sees them (a window's own, not its storage's); none: 0 x 0.
template <class T>
std::pair<double, double> shape_of(const T& x) {
    if constexpr (std::is_base_of_v<pycauset::MatrixBase, T>) return {static_cast<double>(x.rows()), static_cast<double>(x.cols())};
    else if constexpr (is_engine_v<T>) return {static_cast<double>(x.get_rows()), static_cast<double>(x.get_cols())};
    else if constexpr (is_engine_ptr_v<T>) return x ? shape_of(*x) : std::pair{0.0, 0.0};
    else return {0.0, 0.0};
}

// Whether an argument is an engine object whose storage is still to be computed.
template <class T>
bool computed_when_read(const T& x) {
    if constexpr (is_engine_v<T>) {
        return pycauset::computed_when_read(x.shared_mapper());
    } else if constexpr (is_engine_ptr_v<T>) {
        return x && computed_when_read(*x);
    } else {
        return false;
    }
}

// The views of a call's engine operands, taken with the GIL held.
template <size_t N>
class Views {
public:
    const PersistentObject* of(const PersistentObject* x) {
        if (x == nullptr) return nullptr;
        for (size_t k = 0; k < count_; ++k)
            if (source_[k] == x) return view_[k].get();
        x->require_open();  // (a view of a closed object would not know it is closed)
        source_[count_] = x;
        view_[count_] = x->clone();
        return view_[count_++].get();
    }

private:
    size_t count_ = 0;
    std::array<const PersistentObject*, N> source_{};
    std::array<std::unique_ptr<PersistentObject>, N> view_;
};

template <size_t N, class T>
decltype(auto) as_given(Views<N>& views, const T& x) {
    if constexpr (is_engine_v<T>) return static_cast<const T&>(*views.of(&x));
    else if constexpr (is_engine_ptr_v<T>) return static_cast<const std::remove_pointer_t<T>*>(views.of(x));
    else return (x);
}
}  // namespace detail

namespace detail {
template <class F, class... Args>
PYCAUSET_SCALAR_INLINE auto run_without_gil(const GilPolicy& how, F f, const Args&... args) {
    static_assert(std::is_empty_v<F>, "without_gil: the body captures nothing; pass what it reads as arguments");
    static_assert(!(detail::hides_an_object<Args>() || ...),
                  "without_gil: pass an engine object itself (*p), not its smart pointer or a closure over it, and no Python object");
    using Given = std::tuple<decltype(detail::as_given(std::declval<detail::Views<sizeof...(Args)>&>(), args))...>;
    using R = decltype(std::apply(f, std::declval<const Given&>()));
    static_assert(!std::is_reference_v<R> && !std::is_pointer_v<R>, "without_gil: the result may not point into an operand's view");
    double elements = how.elements.value_or(0.0);
    if (!how.elements) {
        const auto add = [&](const auto& x) {
            const auto [r, c] = detail::shape_of(x);
            elements += how.work == Work::Cubic ? r * c * std::min(r, c) : r * c;
        };
        (add(args), ...);
    }
    const double watch_from = pycauset::core::watch_from_elements();
    const bool keep = elements < (how.from == Release::Early ? std::min(watch_from, static_cast<double>(kGilFreeElements)) : watch_from);
    if (keep && !(detail::computed_when_read(args) || ...)) return static_cast<R>(f(args...));
    detail::Views<sizeof...(Args)> views;  // (before release: taken, and let go, with the GIL held)
    const Given given{detail::as_given(views, args)...};
    if (keep) return static_cast<R>(std::apply(f, given));
    GilRelease release;
    std::optional<pycauset::BlasTurn> turn;  // (after release: waited for with the GIL let go)
    if (how.work == Work::Cubic && how.blas) turn.emplace(elements);
    if (elements < watch_from) return static_cast<R>(std::apply(f, given));
    if constexpr (std::is_void_v<R>) {
        pycauset::core::run_watched([&] { std::apply(f, given); });
    } else {
        std::optional<R> out;
        pycauset::core::run_watched([&] { out.emplace(std::apply(f, given)); });
        return R(std::move(*out));
    }
}
}  // namespace detail

// (Each is a step of what Python runs: a preview of several calls goes on past it, Plan::outcome.)
template <class F, class... Args>
auto without_gil(const GilPolicy& how, F f, const Args&... args) {
    return pycauset::core::Plan::outcome([&] { return detail::run_without_gil(how, f, args...); });
}

template <class F, class... Args>
    requires(!std::is_same_v<F, GilPolicy>)
auto without_gil(F f, const Args&... args) {
    return without_gil(GilPolicy{}, f, args...);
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

// without_gil for a binding whose whole body is engine work on its arguments (bug catalog 632):
// `m.def("outer", watched([](const VectorBase& a, const VectorBase& b) { ... }))`. A body that takes a
// Python object does not compile: convert the object first, as the binding's own wrapper.
// Bindings that each decided for themselves left ~10 entries holding the GIL over seconds of work
// (round 14's gil.py; the audit test, tests/engine/test_gil_audit.py, finds the next one).
namespace detail {
template <class F, class R, class... Args>
auto watched_call(F f, R (F::*)(Args...) const) {
    return [f](Args... args) -> R { return without_gil(f, args...); };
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
