// The order layer's test hooks (documentation/internals/Order Layer.md, "Testing"): a family run
// on a chosen representation, so the route-equality tests compare representations directly
// (tests/engine/test_order_points.py). Private names; the public calls reach the families
// through the matrix engine and, from M4 (#11), the causal set.
#include "numpy_import.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/math/Access.hpp"
#include "bindings_common.hpp"

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>
#include <optional>
#include <string>

#include "pycauset/causet/Spacetime.hpp"
#include "pycauset/causet/Sprinkler.hpp"
#include "pycauset/math/CausalMatrix.hpp"
#include "pycauset/math/ExactSum.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/order/EmbeddedPoints.hpp"
#include "pycauset/order/Edges.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include "pycauset/order/StoredBits.hpp"

using namespace pycauset;

namespace {

using F64 = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Points as an n x d array (a row per point) to the coordinate-major layout.
std::vector<double> coordinate_major(const F64& pts, uint64_t d) {
    if (pts.ndim() != 2 || static_cast<uint64_t>(pts.shape(1)) != d)
        throw std::invalid_argument("points: an n x " + std::to_string(d) + " array");
    const uint64_t n = static_cast<uint64_t>(pts.shape(0));
    const double* p = pts.data();
    std::vector<double> c(n * d);
    for (uint64_t k = 0; k < n; ++k)
        for (uint64_t a = 0; a < d; ++a) c[a * n + k] = p[k * d + a];
    return c;
}

// The relation behind a Python object: embedded points, or a bool matrix's relation (stored bits,
// or the points of a causal matrix whose bits are not built). `hold` keeps the matrix alive.
std::shared_ptr<const order::Relation> rel_of(const py::object& o, std::shared_ptr<MatrixBase>& hold) {
    if (py::isinstance<order::EmbeddedPoints>(o)) return o.cast<std::shared_ptr<order::EmbeddedPoints>>();
    if (py::isinstance<order::Edges>(o)) return o.cast<std::shared_ptr<order::Edges>>();
    hold = o.cast<std::shared_ptr<MatrixBase>>();
    auto r = order::relation_of(*hold);
    if (!r) throw std::invalid_argument("_order_family: a bool matrix (stored bits), _EmbeddedPoints or _Edges");
    return r;
}

// Notices raised where no Python warning could be (a thread without the GIL), for the next
// one that can (and pycauset's flush: _take_build_notices): (text, warning class).
std::mutex g_notice_mutex;
std::vector<std::pair<std::string, const char*>> g_notices;

void warn_all(std::vector<std::pair<std::string, const char*>>& all) {
    const py::module_ w = py::module_::import("pycauset._internal.warnings");
    for (const auto& [t, category] : all) w.attr("warn")(t, w.attr(category));
}

}  // namespace
std::string pycauset_bindings::build_notice_text(uint64_t n, uint64_t bytes, const char* from) {
    char size[64];
    const double b = static_cast<double>(bytes);
    if (b >= 1e9) std::snprintf(size, sizeof size, "%.1f GB", b / 1e9);
    else if (b >= 1e6) std::snprintf(size, sizeof size, "%.1f MB", b / 1e6);
    else std::snprintf(size, sizeof size, "%.0f kB", b / 1e3);
    const char* op = core::operation_name(core::NameKey());
    return std::string("building the bits of ") + from + " (" + std::to_string(n) + " elements, " +
           size + ")" + (op ? std::string(" for ") + op : std::string()) +
           ": this operation reads the bits, which the order layer does not answer without them. They are built "
           "once and kept. To make this an error: "
           "warnings.simplefilter('error', pycauset.PyCausetPerformanceWarning).";
}

namespace {
// Builds of at least this many bytes are announced (smaller bits cost less than noticing them:
// 64 MiB is about 32,000 elements). _set_build_notice_bytes changes it (the tests).
std::atomic<uint64_t> g_notice_bytes{uint64_t{64} << 20};

void build_notice(uint64_t n, uint64_t bytes, const char* from) {
    if (bytes < g_notice_bytes.load(std::memory_order_relaxed)) return;
    pycauset_bindings::notice(pycauset_bindings::build_notice_text(n, bytes, from), "PyCausetPerformanceWarning", true);  // may raise: no build
}

// The end of an operation on a Python thread: the notices its thread pool raised, as warnings
// (the work is done: an error filter cannot stop it, so it is reported, not raised).
void flush_notices() {
    {
        const std::lock_guard<std::mutex> lock(g_notice_mutex);
        if (g_notices.empty()) return;
    }
    if (!PyGILState_Check()) return;
    std::vector<std::pair<std::string, const char*>> all;
    {
        const std::lock_guard<std::mutex> lock(g_notice_mutex);
        all.swap(g_notices);
    }
    try {
        warn_all(all);
    } catch (py::error_already_set& e) {
        // An error filter: too late to stop that work, and the operation's result stands. The
        // error is reported as unraisable (sys.unraisablehook: printed), never dropped.
        e.discard_as_unraisable("pycauset: a notice raised on a worker thread despite an error filter on its warning");
    }
}

}  // namespace

// A thread with no Python state (the thread pool's) cannot warn: its notice waits for the next
// one that can. A Python thread that released the GIL (an operation running without it, as
// most do) takes it back for the warning.
void pycauset_bindings::notice(std::string text, const char* category, bool may_raise) {
    if (!PyGILState_Check() && PyGILState_GetThisThreadState() == nullptr) {
        const std::lock_guard<std::mutex> lock(g_notice_mutex);
        g_notices.emplace_back(std::move(text), category);
        return;
    }
    const py::gil_scoped_acquire gil;
    std::vector<std::pair<std::string, const char*>> all;
    {
        const std::lock_guard<std::mutex> lock(g_notice_mutex);
        all.swap(g_notices);
    }
    all.emplace_back(std::move(text), category);
    if (may_raise) return warn_all(all);
    try {
        warn_all(all);
    } catch (py::error_already_set& e) {
        e.discard_as_unraisable("pycauset: a notice raised inside an operation despite an error filter on its warning");
    }
}

void bind_order(py::module_& m) {
    // An edges relation from its lists (tests: the routes-equality suite over the third
    // representation); _edges_lists reads the lists behind a links matrix.
    py::class_<order::Edges, std::shared_ptr<order::Edges>>(m, "_Edges")
        .def(py::init([](uint64_t n, const py::array_t<uint64_t, py::array::c_style | py::array::forcecast>& ptr,
                         const py::array_t<uint32_t, py::array::c_style | py::array::forcecast>& cols) {
                 return std::make_shared<order::Edges>(n, std::vector<uint64_t>(ptr.data(), ptr.data() + ptr.size()),
                                                       std::vector<uint32_t>(cols.data(), cols.data() + cols.size()));
             }),
             py::arg("n"), py::arg("ptr"), py::arg("cols"))
        .def("__len__", [](const order::Edges& e) { return e.rows(); })
        .def_property_readonly("edges", &order::Edges::edges)
        .def("_matrix", [](const std::shared_ptr<order::Edges>& e) -> std::shared_ptr<MatrixBase> {
            return std::shared_ptr<MatrixBase>(order::relation_matrix(e).release());
        });
    m.def(
        "_restrict_bits",
        [](const std::shared_ptr<MatrixBase>& mat, const py::array_t<int64_t, py::array::c_style | py::array::forcecast>& idx)
            -> std::shared_ptr<MatrixBase> {
            if (!mat) throw std::invalid_argument("_restrict_bits: matrix must not be None");
            const auto r = order::relation_of(*mat);
            if (!r) throw std::invalid_argument("_restrict_bits: a causal matrix (bool triangle)");
            std::vector<uint64_t> ix(idx.data(), idx.data() + idx.size());
            for (const int64_t v : std::vector<int64_t>(idx.data(), idx.data() + idx.size()))
                if (v < 0) throw std::invalid_argument("_restrict_bits: negative element");
            std::unique_ptr<TriangularMatrix<bool>> out;
            {
                py::gil_scoped_release nogil;
                out = order::restriction(*r, ix);
            }
            return std::shared_ptr<MatrixBase>(out.release());
        },
        py::arg("matrix"), py::arg("elements"), "Internal: the sub-order on increasing elements, as stored bits.");
    m.def(
        "_edges_lists",
        [](const std::shared_ptr<MatrixBase>& mat) -> py::object {
            if (!mat) throw std::invalid_argument("_edges_lists: matrix must not be None");
            const auto r = order::pending_relation(*mat);
            const order::SparseRows* s = r ? r->sparse() : nullptr;
            if (!s) return py::none();
            py::array_t<int64_t> ptr(static_cast<py::ssize_t>(s->rows + 1));
            py::array_t<int64_t> cols(static_cast<py::ssize_t>(s->edges()));
            for (uint64_t k = 0; k <= s->rows; ++k) ptr.mutable_data()[k] = static_cast<int64_t>(s->ptr[k]);
            for (uint64_t k = 0; k < s->edges(); ++k) cols.mutable_data()[k] = s->cols[k];
            return py::make_tuple(ptr, cols);
        },
        py::arg("matrix"), "Internal: (ptr, cols) of the lists behind a relation matrix held as edges, or None.");
    py::class_<order::EmbeddedPoints, std::shared_ptr<order::EmbeddedPoints>>(m, "_EmbeddedPoints")
        .def(py::init([](const std::shared_ptr<CausalSpacetime>& space, const F64& pts, bool chart) {
                 if (!space) throw std::invalid_argument("space must not be None");
                 const uint64_t d = static_cast<uint64_t>(space->dimension());
                 return std::make_shared<order::EmbeddedPoints>(space, coordinate_major(pts, d),
                                                                static_cast<uint64_t>(pts.shape(0)), chart);
             }),
             py::arg("space"), py::arg("points"), py::arg("chart") = true,
             "Embedded points (the order layer's points representation): n points sorted by time, a row each.")
        .def("__len__", [](const order::EmbeddedPoints& p) { return p.rows(); })
        .def("pair", &order::EmbeddedPoints::pair, py::arg("i"), py::arg("j"))
        // The points, n x d (a read-only view of the stored coordinate-major array).
        .def_property_readonly("coordinates", [](const std::shared_ptr<order::EmbeddedPoints>& p) {
            const auto n = static_cast<py::ssize_t>(p->rows());
            const auto d = static_cast<py::ssize_t>(p->space().dimension());
            const auto e = static_cast<py::ssize_t>(sizeof(double));
            py::array_t<double> a({n, d}, {e, n * e}, p->coords(), py::cast(p));
            py::detail::array_proxy(a.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
            return a;
        })
        .def_property_readonly("has_chart", [](const order::EmbeddedPoints& p) { return p.dominance() != nullptr; });

    // The causal matrix of points (RelationMatrix.hpp): a TriangularMatrix bool whose bits are built
    // from the points the first time an operation reads them.
    order::set_build_notice(&build_notice);
    core::set_operation_end_hook(&flush_notices);
    m.def(
        "_relation_matrix",
        [](const std::shared_ptr<order::EmbeddedPoints>& p) -> std::shared_ptr<MatrixBase> {
            if (!p) throw std::invalid_argument("_relation_matrix: points must not be None");
            return std::shared_ptr<MatrixBase>(order::relation_matrix(p).release());
        },
        py::arg("points"), "The causal matrix of embedded points, its bits built when an operation needs them.");
    // A sprinkle as embedded points (Sprinkler::sprinkle_points, natural labelling).
    m.def(
        "_sprinkle_points",
        [](const std::shared_ptr<CausalSpacetime>& space, uint64_t n, uint64_t seed) {
            if (!space) throw std::invalid_argument("spacetime must not be None");
            return without_gil(sized(static_cast<double>(n)), [](auto& space, uint64_t n, uint64_t seed) {
                return std::make_shared<order::EmbeddedPoints>(space, Sprinkler::sprinkle_points(*space, n, seed), n);
            }, space, n, seed);
        },
        py::arg("spacetime"), py::arg("n"), py::arg("seed"));

    // Row i (column false: i's future) or column i (true: its past) of a causal matrix (a strict
    // upper bool triangle in natural labelling, no view) from its relation: the points of a set
    // whose bits are not built answer without building them. n bools.
    m.def(
        "_order_line",
        [](const std::shared_ptr<MatrixBase>& c, uint64_t i, bool column) {
            if (!cls::causal(*c))
                throw std::invalid_argument("_order_line: a causal matrix (strict upper bool triangle, no view)");
            const uint64_t n = c->rows();
            if (i >= n) throw std::out_of_range("_order_line: element out of range");
            const auto r = order::relation_of(*c);
            py::array_t<bool> out(static_cast<py::ssize_t>(n));
            bool* y = out.mutable_data();
            {
                py::gil_scoped_release nogil;
                order::line(*r, i, column, y);
            }
            return out;
        },
        py::arg("matrix"), py::arg("index"), py::arg("column"));

    // The causal matrix of a set's points after the elements `changed` moved (labels kept):
    // RelationMatrix.hpp, moved_matrix.
    m.def(
        "_moved_matrix",
        [](const std::shared_ptr<MatrixBase>& before, const std::shared_ptr<order::EmbeddedPoints>& moved,
           const std::vector<uint64_t>& changed) -> std::shared_ptr<MatrixBase> {
            if (!before || !moved) throw std::invalid_argument("_moved_matrix: arguments must not be None");
            return without_gil([](auto& before, auto& moved, auto& changed) {
                return std::shared_ptr<MatrixBase>(order::moved_matrix(before, moved, changed).release());
            }, *before, moved, changed);
        },
        py::arg("matrix"), py::arg("points"), py::arg("changed"));

    // A natural labelling of a bool matrix's relation (math/CausalMatrix.hpp): (the relabelled
    // causal matrix, labels as int64).
    m.def(
        "_natural_labelling",
        [](const std::shared_ptr<MatrixBase>& b) {
            if (!b) throw std::invalid_argument("_natural_labelling: matrix must not be None");
            NaturalLabelling r = without_gil([](auto& b) { return natural_labelling(b); }, *b);
            py::array_t<int64_t> labels(static_cast<py::ssize_t>(r.labels.size()));
            std::copy(r.labels.begin(), r.labels.end(), labels.mutable_data());
            return py::make_tuple(std::shared_ptr<MatrixBase>(r.matrix.release()), labels);
        },
        py::arg("matrix"));

    // The transitive closure of a causal matrix of direct relations (any representation: stored
    // bits, edges), as stored bits (order/Families.hpp, closure).
    m.def(
        "_closure",
        [](const std::shared_ptr<MatrixBase>& mat) -> std::shared_ptr<MatrixBase> {
            if (!mat) throw std::invalid_argument("_closure: matrix must not be None");
            const auto r = order::relation_of(*mat);
            if (!r) throw std::invalid_argument("_closure: a causal matrix (strict upper bool triangle)");
            return std::shared_ptr<MatrixBase>(
                without_gil(sized(static_cast<double>(mat->rows()) * static_cast<double>(mat->rows())),
                            [](auto& r) { return order::closure(*r); }, r)
                    .release());
        },
        py::arg("matrix"));
    // Transitive percolation's order, from the generator's stream key (synthetic.py).
    m.def(
        "_percolation",
        [](uint64_t n, double p, uint64_t key) -> std::shared_ptr<MatrixBase> {
            return std::shared_ptr<MatrixBase>(
                without_gil(sized(static_cast<double>(n) * static_cast<double>(n)),
                            [](uint64_t n, double p, uint64_t key) { return order::percolation(n, p, key); }, n, p, key)
                    .release());
        },
        py::arg("n"), py::arg("p"), py::arg("key"));
    m.def(
        "_is_order_matrix",
        [](const MatrixBase& c) {
            return cls::causal(c) != nullptr;
        },
        py::arg("matrix"), "Internal: a causal matrix as the order layer reads it (strict upper bool triangle, no view).");
    // The points as an n x d float64 matrix (a causal set's saved payload).
    m.def(
        "_points_matrix",
        [](const order::EmbeddedPoints& p) -> std::shared_ptr<MatrixBase> {
            const uint64_t n = p.rows(), d = static_cast<uint64_t>(p.space().dimension());
            auto made = pycauset::new_matrix(pycauset::core::Shape::of<double>(n, d), pycauset::core::How::Once);
            const double* c = p.coords();
            pycauset::io::write_rows<double>(cls::expect<DenseMatrix<double>>(*made.out), d, [&](uint64_t k0, uint64_t k1, double* o) {
                for (uint64_t k = k0; k < k1; ++k)
                    for (uint64_t a = 0; a < d; ++a) o[(k - k0) * d + a] = c[a * n + k];
            });
            return std::move(made.out);
        },
        py::arg("points"));
    // Builds a causal matrix's bits now, as asked (no notice): a no-op once built or for stored bits.
    m.def(
        "_build_bits",
        [](const std::shared_ptr<MatrixBase>& c) {
            if (!order::pending_relation(*c)) return false;
            return without_gil([](auto& c) { return order::build_planned(c); }, *c);
        },
        py::arg("matrix"));

    // The order layer's route (RelationMatrix.hpp, Route): "auto", "bits", "points", "points-rows";
    // returns the previous one.
    m.def(
        "_set_order_route",
        [](const std::string& name) {
            static const std::pair<const char*, order::Route> names[] = {{"auto", order::Route::Auto},
                                                                         {"bits", order::Route::Bits},
                                                                         {"points", order::Route::Points},
                                                                         {"points-rows", order::Route::PointsRows}};
            const order::Route prev = order::route();
            const char* prev_name = "auto";
            for (const auto& [k, v] : names)
                if (v == prev) prev_name = k;
            for (const auto& [k, v] : names)
                if (name == k) {
                    order::set_route(v);
                    return std::string(prev_name);
                }
            throw std::invalid_argument("order route: \"auto\", \"bits\", \"points\" or \"points-rows\", got \"" + name + "\"");
        },
        py::arg("route"));

    m.def(
        "_set_build_notice_bytes",
        [](uint64_t bytes) { return g_notice_bytes.exchange(bytes); }, py::arg("bytes"),
        "The size from which building a causal matrix's bits is announced; returns the previous one.");
    m.def(
        "_take_build_notices",
        [] {
            const std::lock_guard<std::mutex> lock(g_notice_mutex);
            std::vector<std::string> out;
            for (auto& [t, category] : g_notices) out.push_back(std::move(t));
            g_notices.clear();
            return out;
        },
        "The notices raised on threads without the GIL since the last call (emitted as warnings by pycauset).");

    // The row test of a space on n points (a row per point): point i against [j0, j1), as the
    // earlier point or the later one; the words, LSB first.
    m.def(
        "_row_test",
        [](const std::shared_ptr<CausalSpacetime>& space, const F64& pts, uint64_t i, uint64_t j0, uint64_t j1,
           bool later) {
            const uint64_t d = static_cast<uint64_t>(space->dimension()), n = static_cast<uint64_t>(pts.shape(0));
            if (i >= n || j0 > j1 || j1 > n) throw std::out_of_range("_row_test: indices out of range");
            const std::vector<double> c = coordinate_major(pts, d);
            py::array_t<uint64_t> out(static_cast<py::ssize_t>(words_of(j1 - j0)));
            space->row_test(c.data(), n, i, j0, j1, later, out.mutable_data());
            return out;
        },
        py::arg("space"), py::arg("points"), py::arg("i"), py::arg("j0"), py::arg("j1"), py::arg("later"));

    // The space's any_precedes (the conformance suite): whether a point of points[p0:p1] precedes v.
    m.def(
        "_any_precedes",
        [](const std::shared_ptr<CausalSpacetime>& space, const F64& pts, uint64_t p0, uint64_t p1, const F64& v) {
            const uint64_t d = static_cast<uint64_t>(space->dimension()), n = static_cast<uint64_t>(pts.shape(0));
            if (p0 > p1 || p1 > n || static_cast<uint64_t>(v.size()) != d)
                throw std::out_of_range("_any_precedes: indices or v out of range");
            const std::vector<double> c = coordinate_major(pts, d);
            return space->any_precedes(c.data(), n, p0, p1, v.data());
        },
        py::arg("space"), py::arg("points"), py::arg("p0"), py::arg("p1"), py::arg("v"));

    // One family on one representation. family: "product" (x: n or n x w float64; transposed;
    // one_digit), "closure" (x, sign, one_digit), "product_int" (x: int64), "count_product" (x:
    // bool), "relation_count", "chain_ranks", "links", "materialise" (the row words of the result, the
// triangle layout).
    m.def(
        "_order_family",
        [](const py::object& rel, const std::string& family, const py::object& x, bool transposed, int sign,
           bool one_digit) -> py::object {
            std::shared_ptr<MatrixBase> hold;
            const auto r = rel_of(rel, hold);
            const order::Relation& R = *r;
            const int parts = one_digit ? exact::kOneDigit : exact::kMaxParts;
            const uint64_t nx = transposed ? R.rows() : R.cols(), ny = transposed ? R.cols() : R.rows();
            if (family == "product" || family == "closure") {
                const F64 a = x.cast<F64>();
                const uint64_t w = a.ndim() == 2 ? static_cast<uint64_t>(a.shape(1)) : 1;
                if (static_cast<uint64_t>(a.shape(0)) != nx) throw std::invalid_argument("_order_family: x has the wrong length");
                py::array_t<double> y(a.ndim() == 2 ? std::vector<py::ssize_t>{static_cast<py::ssize_t>(ny), static_cast<py::ssize_t>(w)}
                                                    : std::vector<py::ssize_t>{static_cast<py::ssize_t>(ny)});
                const double* xp = a.data();
                double* yp = y.mutable_data();
                py::gil_scoped_release nogil;
                if (family == "product") order::product<double>(R, transposed, xp, w, yp, parts);
                else order::closure_product(R, sign, xp, w, yp, parts);
                return y;
            }
            if (family == "product_int") {
                const auto a = x.cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>();
                if (static_cast<uint64_t>(a.size()) != nx) throw std::invalid_argument("_order_family: x has the wrong length");
                py::array_t<int64_t> y(static_cast<py::ssize_t>(ny));
                const int64_t* xp = a.data();
                int64_t* yp = y.mutable_data();
                py::gil_scoped_release nogil;
                order::product_int<int64_t>(R, transposed, xp, yp);
                return y;
            }
            if (family == "count_product") {
                const auto a = x.cast<py::array_t<bool, py::array::c_style | py::array::forcecast>>();
                if (static_cast<uint64_t>(a.size()) != nx) throw std::invalid_argument("_order_family: x has the wrong length");
                std::vector<uint64_t> bits(words_of(nx) + 1, 0);
                pycauset_bindings::numpy_import::pack_bool_rows(a.data(), 0, 1, 1, nx, bits.data(), 0);
                py::array_t<int64_t> y(static_cast<py::ssize_t>(ny));
                int64_t* yp = y.mutable_data();
                py::gil_scoped_release nogil;
                order::count_product(R, transposed, bits.data(), nx, yp);
                return y;
            }
            if (family == "relation_count") {
                uint64_t c;
                {
                    py::gil_scoped_release nogil;
                    c = order::relation_count(R);
                }
                return py::int_(c);
            }
            if (family == "chain_ranks") {
                std::vector<uint32_t> rk;
                {
                    py::gil_scoped_release nogil;
                    rk = order::chain_ranks(R);
                }
                py::array_t<uint32_t> y(static_cast<py::ssize_t>(rk.size()));
                if (!rk.empty()) std::memcpy(y.mutable_data(), rk.data(), rk.size() * sizeof(uint32_t));
                return y;
            }
            if (family == "intervals") {  // x: (kmax, layers); returns (abundances, [layer row words])
                const auto kl = x.cast<std::pair<uint64_t, uint64_t>>();
                order::IntervalCounts ic;
                {
                    py::gil_scoped_release nogil;
                    ic = order::intervals(R, kl.first, kl.second);
                }
                py::array_t<int64_t> counts(static_cast<py::ssize_t>(ic.abundances.size()));
                for (size_t k = 0; k < ic.abundances.size(); ++k) counts.mutable_data()[k] = static_cast<int64_t>(ic.abundances[k]);
                py::list lists;
                for (const auto& e : ic.layers) {
                    const order::SparseRows& sr = *e->sparse();
                    py::array_t<int64_t> ptr(static_cast<py::ssize_t>(sr.rows + 1)), cols(static_cast<py::ssize_t>(sr.edges()));
                    for (uint64_t k = 0; k <= sr.rows; ++k) ptr.mutable_data()[k] = static_cast<int64_t>(sr.ptr[k]);
                    for (uint64_t k = 0; k < sr.edges(); ++k) cols.mutable_data()[k] = sr.cols[k];
                    lists.append(py::make_tuple(ptr, cols));
                }
                return py::make_tuple(counts, lists);
            }
            if (family == "links" || family == "materialise") {
                std::unique_ptr<TriangularMatrix<bool>> L;
                {
                    py::gil_scoped_release nogil;
                    L = family == "links" ? order::materialise(*order::links(R)) : order::materialise(R);
                }
                const uint64_t n = L->rows();
                const uint64_t words = n < 2 ? 0 : (pycauset::access::layout_of(*L).offset(n - 1) + words_of(L->row_bits(n - 1)) * 8) / 8;
                py::array_t<uint64_t> y(static_cast<py::ssize_t>(words));
                if (words) std::memcpy(y.mutable_data(), L->require_mapper()->get_data(PYCAUSET_READ), words * 8);
                return y;
            }
            throw std::invalid_argument("_order_family: no family '" + family + "'");
        },
        py::arg("relation"), py::arg("family"), py::arg("x") = py::none(), py::arg("transposed") = false,
        py::arg("sign") = 1, py::arg("one_digit") = false);
}
