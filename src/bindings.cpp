#include "bindings/bindings_common.hpp"

#include <atomic>
#include <cstdio>

#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/MemoryGovernor.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/vector/VectorBase.hpp"

namespace {
// Long calls (core/LongRun.hpp): the operation's calling thread checks Python's signals (Ctrl-C)
// between chunks, holding the GIL only for that, and writes one updating progress line to stderr
// for loops that run longer than 5 seconds (pycauset.set_progress).
std::atomic<bool> g_progress_on{true};

bool python_interrupt_pending() {
    if (PyGILState_Check()) return PyErr_CheckSignals() != 0;
    if (must_not_retake_gil()) return true;  // stop: the call unwinds and its thread is parked
    py::gil_scoped_acquire gil;
    return PyErr_CheckSignals() != 0;
}

void format_seconds(double s, char* out, size_t n) {
    const long t = static_cast<long>(s + 0.5);
    if (t >= 3600) std::snprintf(out, n, "%ld h %02ld min", t / 3600, (t % 3600) / 60);
    else if (t >= 60) std::snprintf(out, n, "%ld min %02ld s", t / 60, t % 60);
    else std::snprintf(out, n, "%ld s", t);
}

void python_progress(double fraction, double elapsed, double remaining, bool done) {
    if (!g_progress_on.load()) return;
    char a[32], b[32], line[160];
    format_seconds(elapsed, a, sizeof a);
    if (done) {
        std::snprintf(line, sizeof line, "\rpycauset: done in %s%-32s\n", a, "");
    } else {
        format_seconds(remaining, b, sizeof b);
        std::snprintf(line, sizeof line, "\rpycauset: %3.0f%% after %s, about %s left   ", 100.0 * fraction, a, b);
    }
    const bool held = PyGILState_Check();
    if (!held && must_not_retake_gil()) return;
    PyGILState_STATE st{};
    if (!held) st = PyGILState_Ensure();
    PySys_WriteStderr("%s", line);
    if (!held) PyGILState_Release(st);
}

void python_notice(const char* text) {
    const bool held = PyGILState_Check();
    if (!held && must_not_retake_gil()) return;
    PyGILState_STATE st{};
    if (!held) st = PyGILState_Ensure();
    PySys_WriteStderr("\n%s\n", text);
    if (!held) PyGILState_Release(st);
}
}  // namespace

PYBIND11_MODULE(_pycauset, m) {
    g_main_thread_ident = py::module_::import("threading").attr("main_thread")().attr("ident").cast<unsigned long>();
    pycauset::core::set_interrupt_poll(&python_interrupt_pending);
    pycauset::core::set_progress_report(&python_progress);
    pycauset::core::set_notice_report(&python_notice);
    m.def("_set_progress", [](bool on) { return g_progress_on.exchange(on); }, py::arg("on"),
          "Internal: progress lines for long calls on (True) or off; returns the previous setting.");
    m.def("_set_progress_after", [](double s) { pycauset::core::set_progress_after(s); }, py::arg("seconds"),
          "Internal (tests): seconds a parallel loop runs before it reports progress (default 5).");
    m.def("_set_long_call_inline_below", [](double s) { pycauset::core::set_long_call_inline_below(s); },
          py::arg("seconds"),
          "Internal (tests): LAPACK calls estimated under this many seconds run without the watching thread (default 1).");
    // Lazy products are computed where they are first read, often inside a call that holds
    // the GIL (an element read): run that computation, and the wait for another thread's,
    // without it (MemoryMapper::set_runner; as `@` released it when it computed eagerly).
    MemoryMapper::set_runner([](const std::function<void()>& body) {
        if (PyGILState_Check()) {
            GilRelease release;
            body();
        } else {
            body();
        }
    });
    m.doc() = "PyCauset: High-performance Causal Set Theory library";

    // pycauset::dtype_error is a TypeError, pycauset::linalg_error NumPy's LinAlgError
    // (core/Errors.hpp).
    // Local to _pycauset: a global translator applied to every pybind11 module of this ABI.
    py::register_local_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const pycauset::interrupted&) {
            // PyErr_CheckSignals raised the KeyboardInterrupt (or another signal handler's
            // exception) already: it goes on as it is.
            if (!PyErr_Occurred()) PyErr_SetNone(PyExc_KeyboardInterrupt);
        } catch (const pycauset::dtype_error& e) {
            PyErr_SetString(PyExc_TypeError, e.what());
        } catch (const pycauset::storage_error& e) {
            PyErr_SetString(PyExc_MemoryError, e.what());
        } catch (const pycauset::io_error& e) {
            PyErr_SetString(PyExc_OSError, e.what());
        } catch (const py::cast_error& e) {
            // A value of the wrong type reached a pybind11 cast: TypeError, as NumPy raises
            // (it surfaced as RuntimeError "Unable to cast").
            PyErr_SetString(PyExc_TypeError, e.what());
        } catch (const pycauset::linalg_error& e) {
            // NumPy's own class, so `except np.linalg.LinAlgError` works as with NumPy.
            py::object cls = py::module_::import("numpy.linalg").attr("LinAlgError");
            PyErr_SetString(cls.ptr(), e.what());
        }
    });

    pycauset::install_blas_guard();  // fork / exit wait for BLAS calls in flight (VERIFY 220)
    pycauset::init_thread_budget();  // the OpenBLAS default (core/ParallelUtils.hpp)

    // The base class shells first, so every signature names them: functions bound before a class
    // showed its C++ name (`-> pycauset::VectorBase`). The bind_* files add
    // the methods to these.
    py::class_<pycauset::MatrixBase, std::shared_ptr<pycauset::MatrixBase>>(m, "MatrixBase");
    py::class_<pycauset::VectorBase, std::shared_ptr<pycauset::VectorBase>>(m, "VectorBase");

    bind_core_classes(m);
    bind_matrix_classes(m);
    bind_vector_classes(m);
    bind_math_ops(m);
    bind_causet_classes(m);

    // --- Memory Governor ---
    py::class_<pycauset::core::MemoryGovernor>(m, "MemoryGovernor")
        .def_static("instance", &pycauset::core::MemoryGovernor::instance, py::return_value_policy::reference)
        .def("get_total_system_ram", &pycauset::core::MemoryGovernor::get_total_system_ram)
        .def("get_available_system_ram", &pycauset::core::MemoryGovernor::get_available_system_ram)
        .def("get_safety_margin", &pycauset::core::MemoryGovernor::get_safety_margin)
        .def("can_fit_in_ram", &pycauset::core::MemoryGovernor::can_fit_in_ram, py::arg("bytes"));
}
