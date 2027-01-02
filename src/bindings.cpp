#include "bindings/bindings_common.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <vector>
#include <cstdio>
#include <cstring>
#include <mutex>

#include "pycauset/compute/cpu/Blas.hpp"
#include "pycauset/core/Errors.hpp"
#include "pycauset/core/DebugTrace.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/Operators.hpp"
#include "pycauset/core/ReadBound.hpp"
#include "pycauset/core/WorkCount.hpp"
#include "pycauset/core/TimeLeft.hpp"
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

}  // namespace
thread_local int t_gil_kept = 0;  // (bindings_common.hpp GilKept)
std::atomic<uint64_t> g_gil_releases{0};  // (bindings_common.hpp GilRelease)
namespace {
// The GIL audit (core/LongRun.hpp set_gil_audit): a fan-out point reached while this thread
// holds the GIL records the Python frames above the call (the innermost three), with the
// operation's name. Read and cleared by _gil_audit.
std::mutex g_gil_audit_m;
std::vector<std::string> g_gil_audit;
}  // namespace
void pycauset_bindings::gil_probe(const char* where) {
    if (t_gil_kept > 0 || !PyGILState_Check()) return;
    std::string entry = where;
    if (const char* op = pycauset::core::operation_name(pycauset::core::NameKey())) entry += std::string(" [") + op + "]";
    PyFrameObject* f = PyEval_GetFrame();  // borrowed
    Py_XINCREF(f);
    for (int depth = 0; f && depth < 3; ++depth) {
        PyCodeObject* code = PyFrame_GetCode(f);
        const char* file = PyUnicode_AsUTF8(code->co_filename);
        const char* fn = PyUnicode_AsUTF8(code->co_name);
        const char* slash = file ? std::strrchr(file, '/') : nullptr;
        entry += std::string(" < ") + (slash ? slash + 1 : (file ? file : "?")) + ":" +
                 std::to_string(PyFrame_GetLineNumber(f)) + " " + (fn ? fn : "?");
        Py_DECREF(code);
        PyFrameObject* back = PyFrame_GetBack(f);
        Py_DECREF(f);
        f = back;
    }
    Py_XDECREF(f);
    std::lock_guard<std::mutex> lk(g_gil_audit_m);
    if (g_gil_audit.size() < 10000) g_gil_audit.push_back(std::move(entry));
}
namespace {

void format_seconds(double s, char* out, size_t n) {
    const long t = static_cast<long>(s + 0.5);
    if (t >= 3600) std::snprintf(out, n, "%ld h %02ld min", t / 3600, (t % 3600) / 60);
    else if (t >= 60) std::snprintf(out, n, "%ld min %02ld s", t / 60, t % 60);
    else std::snprintf(out, n, "%ld s", t);
}

// One line, rewritten in place (at most twice a second; the watcher draws it so):
//   pycauset eigenvalues          [########------------]  41%  12 s spent, ~17 s left
// The bar is a moving block when the fraction is unknown. Erased (not left behind) at the end.
// In log style (stderr is a file: a batch job's log), the same text as a plain line once a
// minute, nothing erased: `\r` frames twice a second filled a 10-hour job's log with ~70,000.
// Every line PyCauset writes (the progress line, notices, debug events), from whichever thread
// decided: it takes the GIL to write. sys.stderr.write is Python code (pytest's capture, a
// notebook's stream), so a Ctrl-C still pending when it runs is raised inside it; and
// PySys_WriteStderr, used here before, drops whatever the write raised: the KeyboardInterrupt
// was lost and the call ran on to its end, as if Ctrl-C had never been pressed (bug catalog 634:
// "DID NOT RAISE" in the Ctrl-C tests, under load). A KeyboardInterrupt from the write is sent
// again (PyErr_SetInterrupt), for the call's next check; an exception already set stays set.
void write_stderr(const char* text) {
    const bool held = PyGILState_Check();
    if (!held && must_not_retake_gil()) return;
    PyGILState_STATE st{};
    if (!held) st = PyGILState_Ensure();
    {
        py::error_scope keep;  // an exception already set (a Ctrl-C the call is unwinding with) stays
        bool interrupted = false;
        PyObject* err = PySys_GetObject("stderr");  // borrowed
        if (err == nullptr || err == Py_None) {
            std::fputs(text, stderr);
        } else if (PyObject* r = PyObject_CallMethod(err, "write", "s", text)) {
            Py_DECREF(r);
        } else {
            interrupted = PyErr_ExceptionMatches(PyExc_KeyboardInterrupt);
            PyErr_Clear();
            if (!interrupted) std::fputs(text, stderr);  // as PySys_WriteStderr: a broken sys.stderr
        }
        if (interrupted) PyErr_SetInterrupt();
    }
    if (!held) PyGILState_Release(st);
}

constexpr int kBarWidth = 20;
constexpr int kLineWidth = 120;
constexpr int64_t kBarInterval = 400'000'000, kLogInterval = 60'000'000'000;
std::atomic<int64_t> g_last_draw_ns{0};
std::atomic<bool> g_progress_log{false};

void python_progress(const char* name, double fraction, double elapsed, double remaining, bool done) {
    if (!g_progress_on.load()) return;
    const bool log = g_progress_log.load();
    char line[256];
    if (done) {
        if (log) {  // the next call's first line is not held back by this one's last
            g_last_draw_ns.store(0);
            return;
        }
        std::snprintf(line, sizeof line, "\r%*s\r", kLineWidth, "");
    } else {
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
        int64_t last = g_last_draw_ns.load();
        if (now - last < (log ? kLogInterval : kBarInterval) || !g_last_draw_ns.compare_exchange_strong(last, now)) return;
        char bar[kBarWidth + 1], pct[8] = "", spent[32], left[48] = "";
        if (fraction >= 0.0) {
            const int filled = std::clamp(static_cast<int>(fraction * kBarWidth + 0.5), 0, kBarWidth);
            for (int k = 0; k < kBarWidth; ++k) bar[k] = k < filled ? '#' : '-';
            std::snprintf(pct, sizeof pct, "%3.0f%%", 100.0 * std::min(fraction, 0.99));
        } else {  // unknown: a block moving along the bar
            const int at = static_cast<int>(elapsed * 2.0) % (kBarWidth - 3);
            for (int k = 0; k < kBarWidth; ++k) bar[k] = (k >= at && k < at + 4) ? '#' : '-';
        }
        bar[kBarWidth] = 0;
        format_seconds(elapsed, spent, sizeof spent);
        if (remaining >= 0.0) {
            char r[32];
            format_seconds(remaining, r, sizeof r);
            std::snprintf(left, sizeof left, ", ~%s left", r);
        } else if (remaining > -1.5) {  // -1: no estimate yet
            std::snprintf(left, sizeof left, ", estimating time left...");
        } else {  // -2: none to come
            std::snprintf(left, sizeof left, ", time left unknown");
        }
        if (log) std::snprintf(line, sizeof line, "pycauset %s [%s] %s  %s spent%s\n", name, bar, pct, spent, left);
        else std::snprintf(line, sizeof line, "\rpycauset %-36.36s [%s] %4s  %s spent%s   ", name, bar, pct, spent, left);
    }
    write_stderr(line);
}

// pycauset.debug_mode's engine events (DebugTrace.hpp): one "[pycauset] kind: text" line each on
// stderr, from whichever thread decided (it takes the GIL to write, as the progress line).
void python_event(const char* kind, const char* text) {
    char line[1000];
    std::snprintf(line, sizeof line, "[pycauset] %.40s: %.900s\n", kind, text);
    write_stderr(line);
}

void python_notice(const char* text) {
    char line[1000];
    std::snprintf(line, sizeof line, "\n%.990s\n", text);
    write_stderr(line);
}
}  // namespace

namespace {
// The operation names a Python thread has open (operation_names.py), innermost last.
thread_local std::vector<std::unique_ptr<pycauset::core::OperationName>> t_operation_scopes;

PyObject* operation_enter(PyObject*, PyObject* name) {
    if (!PyBytes_Check(name)) {
        PyErr_SetString(PyExc_TypeError, "_operation_enter: the name must be bytes");
        return nullptr;
    }
    t_operation_scopes.push_back(std::make_unique<pycauset::core::OperationName>(PyBytes_AS_STRING(name)));
    Py_RETURN_NONE;
}

PyObject* operation_exit(PyObject*, PyObject*) {
    if (!t_operation_scopes.empty()) t_operation_scopes.pop_back();  // (an exit without its enter: nothing)
    Py_RETURN_NONE;
}
}  // namespace

PYBIND11_MODULE(_pycauset, m) {
    g_main_thread_ident = py::module_::import("threading").attr("main_thread")().attr("ident").cast<unsigned long>();
    pycauset::core::set_interrupt_poll(&python_interrupt_pending);
    pycauset::core::set_progress_report(&python_progress);
    pycauset::core::set_notice_report(&python_notice);
    m.def("_set_progress", [](bool on) { return g_progress_on.exchange(on); }, py::arg("on"),
          "Internal: progress lines for long calls on (True) or off; returns the previous setting.");
    pycauset::core::set_gil_probe(&pycauset_bindings::gil_probe);
    m.def("_gil_audit", [](bool on) {
        pycauset::core::set_gil_audit(on);
        std::lock_guard<std::mutex> lk(g_gil_audit_m);
        std::vector<std::string> out;
        out.swap(g_gil_audit);
        return out;
    }, py::arg("on"),
          "Internal: the GIL audit on or off (core/LongRun.hpp); returns, and clears, the engine work "
          "recorded so far that ran while its thread held the GIL.");
    m.def("_gil_releases", []() { return g_gil_releases.load(); },
          "Internal: how many times an engine call has released the GIL (the GIL audit's small calls).");
    m.def("_set_debug_events", [](bool on) {
        pycauset::debug_trace::set_event_sink(on ? &python_event : nullptr);
    }, py::arg("on"), "Internal: the engine's debug-mode events (pycauset.debug_mode) on or off.");
    m.def("_set_progress_log", [](bool log) { return g_progress_log.exchange(log); }, py::arg("log"),
          "Internal: progress as a plain line a minute (True: stderr is a log file) or the bar "
          "rewritten in place; returns the previous style.");
    m.def("_set_progress_after", [](double s) { pycauset::core::set_progress_after(s); }, py::arg("seconds"),
          "Internal (tests): seconds a parallel loop runs before it reports progress (default 5).");
    m.def("_time_left_trace", [](const std::vector<std::pair<double, double>>& samples) {
        pycauset::core::TimeLeft estimator;
        std::vector<double> out;
        out.reserve(samples.size());
        for (const auto& [t, f] : samples) out.push_back(estimator.update(t, f));
        return out;
    }, py::arg("samples"),
          "Internal (tests): the progress line's time left (core/TimeLeft.hpp) after each (seconds, fraction) sample.");
    m.def("_set_watch_from_elements", [](double e) { pycauset::core::set_watch_from_elements(e); },
          py::arg("elements"),
          "Internal (tests): engine calls run watched (Ctrl-C, progress) from this many operand elements on (default 2**18).");
    // _operation_enter(name) / _operation_exit() name the operation the engine's progress lines
    // report (core::OperationName; the outermost name stays) around each public function
    // (operation_names.py). Plain C functions: through pybind11 (a context manager object) the
    // pair cost every public call 1.1 us, pc.trace of a small matrix 4.6 us to NumPy's 2.1.
    static PyMethodDef operation_functions[] = {
        {"_operation_enter", &operation_enter, METH_O,
         "_operation_enter(name: bytes) -> None\n\nInternal: start an operation's name on this thread (the bytes must outlive it)."},
        {"_operation_exit", &operation_exit, METH_NOARGS,
         "_operation_exit() -> None\n\nInternal: end the innermost operation name of this thread."},
        {nullptr, nullptr, 0, nullptr}};
    if (PyModule_AddFunctions(m.ptr(), operation_functions) != 0) throw py::error_already_set();
    m.def("_operators", []() {
        py::list out;
        for (const pycauset::ops::Row& r : pycauset::ops::table()) {
            py::list reads;
            for (size_t b = 0; b < std::size(pycauset::ops::kReadsNames); ++b)
                if (r.steps.reads & (1u << b)) reads.append(py::str(std::string(pycauset::ops::kReadsNames[b])));
            py::list by;
            for (int b = 0; b < pycauset::work::kRoutes; ++b)
                if (r.steps.by & (1u << b)) by.append(py::str(std::string(pycauset::work::kRouteNames[b])));
            for (size_t k = 0; k < std::size(pycauset::ops::kMovedNames); ++k)
                if (r.steps.by & pycauset::ops::moved(static_cast<int>(k))) by.append(py::str(std::string(pycauset::ops::kMovedNames[k])));
            out.append(py::make_tuple(py::str(std::string(r.label)), r.tier == pycauset::ops::Tier::Core, py::tuple(reads),
                                      py::tuple(by), py::str(std::string(r.exempt))));
        }
        return out;
    }, "Internal: the table of public operations (core/Operators.hpp), a list of (label, core, reads, by, exempt): "
       "the name the call boundary reports, whether it is of the core tier, and of its steps the read classes "
       "beyond once ('product', 'factor', 'iterative') and who works them (a shared route of _work_routes, or "
       "'no read', 'fill', 'copy', 'import', 'export' where no value is computed; none: a loop of its own), and why no measured case is required of it "
       "('' when one is).");
    m.def("_work_counted", [](const std::string& route) {
        namespace work = pycauset::work;
        if (route.empty()) return work::total();
        if (route == "kernels") {  // (summed, not total minus library: the library's units would round them)
            double units = 0.0;
            for (int r = 0; r < work::kRoutes; ++r)
                if (static_cast<work::Route>(r) != work::Route::library) units += work::of(static_cast<work::Route>(r));
            return units;
        }
        for (int r = 0; r < work::kRoutes; ++r)
            if (route == work::kRouteNames[r]) return work::of(static_cast<work::Route>(r));
        throw std::invalid_argument("_work_counted: no route " + route);
    }, py::arg("route") = "",
          "Internal: the work units this process has counted so far (core/WorkCount.hpp): over every route, "
          "over the engine's own loops ('kernels'), or of one route ('library', 'map', 'zip', 'reduce', "
          "'scan', 'gather', 'product', 'order').");
    m.def("_work_routes", []() {
        py::list out;
        for (const auto name : pycauset::work::kRouteNames) out.append(py::str(std::string(name)));
        return out;
    }, "Internal: the names of the shared routes work is counted under (core/WorkCount.hpp).");
    m.def("_bound", [](const std::vector<std::string>& reads, const std::vector<uint64_t>& operands, uint64_t result,
                       uint64_t room, uint64_t result_rows, uint64_t factor, uint64_t applied, uint64_t blocks, uint64_t work) {
        uint8_t bits = 0;
        for (const std::string& r : reads) {
            size_t b = 0;
            while (b < std::size(pycauset::ops::kReadsNames) && pycauset::ops::kReadsNames[b] != r) ++b;
            if (b == std::size(pycauset::ops::kReadsNames)) throw std::invalid_argument("_bound: no read class '" + r + "'");
            bits |= static_cast<uint8_t>(1u << b);
        }
        pycauset::ops::Sizes s{operands, result, result_rows, factor, applied, blocks, work};
        const pycauset::ops::Bound b = pycauset::ops::bound(bits, s, room);
        return py::make_tuple(b.read, b.write);
    }, py::arg("reads"), py::arg("operands"), py::arg("result"), py::arg("room"), py::arg("result_rows") = 0,
       py::arg("factor") = 0, py::arg("applied") = 0, py::arg("blocks") = 1, py::arg("work") = 0,
       "Internal: the bound of a read class (core/ReadBound.hpp), (read, written) device bytes of a call whose cost "
       "may contain the classes `reads` (of _operators()' names; empty: once), with the operands' and the result's "
       "bytes, at `room` bytes of memory.");
    // Lazy products are computed where they are first read, often inside a call that holds
    // the GIL (an element read): run that computation, and the wait for another thread's,
    // without it (MemoryMapper::set_runner).
    MemoryMapper::set_runner([](const std::function<void()>& body) {
        if (PyGILState_Check()) {
            // Watched: a lazy product computed on its first read is the long part of that read.
            pycauset::core::OperationName name("computing a lazy result");
            pycauset::core::OperationPhase phase("computing a lazy result");  // inside another call's name
            without_gil(sized(1e18), [](auto* body) { (*body)(); }, &body);
        } else {
            pycauset::core::OperationPhase phase("computing a lazy result");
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
            // PyErr_CheckSignals has raised the KeyboardInterrupt (or another signal handler's
            // exception) already: it goes on as it is.
            if (!PyErr_Occurred()) PyErr_SetNone(PyExc_KeyboardInterrupt);
        } catch (const pycauset::dtype_error& e) {
            PyErr_SetString(PyExc_TypeError, e.what());
        } catch (const pycauset::storage_error& e) {
            PyErr_SetString(PyExc_MemoryError, e.what());
        } catch (const pycauset::io_error& e) {
            if (e.code) PyErr_SetObject(PyExc_OSError, py::make_tuple(e.code, e.what()).ptr());
            else PyErr_SetString(PyExc_OSError, e.what());
        } catch (const py::cast_error& e) {
            // A value of the wrong type reached a pybind11 cast: TypeError, as NumPy raises.
            PyErr_SetString(PyExc_TypeError, e.what());
        } catch (const pycauset::linalg_error& e) {
            // NumPy's own class, so `except np.linalg.LinAlgError` works as with NumPy.
            py::object cls = py::module_::import("numpy.linalg").attr("LinAlgError");
            PyErr_SetString(cls.ptr(), e.what());
        }
    });

    pycauset::limit_blas_spin();     // NumPy's OpenBLAS, if loaded first, spins as briefly as ours
    pycauset::install_blas_guard();  // fork / exit wait for BLAS calls in flight
    pycauset::init_thread_budget();  // the OpenBLAS default (core/ParallelUtils.hpp)

    // The base class shells first, so every signature names them: functions bound before a class
    // showed its C++ name (`-> pycauset::VectorBase`). The bind_* files add
    // the methods to these.
    py::class_<pycauset::MatrixBase, std::shared_ptr<pycauset::MatrixBase>>(m, "MatrixBase");
    py::class_<pycauset::VectorBase, std::shared_ptr<pycauset::VectorBase>>(m, "VectorBase");

    bind_core(m);
    bind_persistence(m);
    bind_diagnostics(m);
    bind_matrix_classes(m);
    bind_vector_classes(m);
    bind_math_ops(m);
    bind_causet_classes(m);
    bind_order(m);
}
