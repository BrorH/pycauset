// The order layer's test hooks (documentation/internals/Order Layer.md, "Testing"): a family run
// on a chosen representation, so the route-equality tests compare representations directly
// (tests/engine/test_order_points.py). Private names; the public calls reach the families
// through the matrix engine and, from M4 (#11), the causal set.
#include "bindings_common.hpp"

#include <cstring>
#include <optional>
#include <string>

#include "pycauset/causet/Spacetime.hpp"
#include "pycauset/math/ExactSum.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/order/EmbeddedPoints.hpp"
#include "pycauset/order/Families.hpp"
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

// The relation behind a Python object: stored bits of a bool matrix, or embedded points.
struct Rel {
    std::optional<order::StoredBits> stored;
    std::shared_ptr<order::EmbeddedPoints> points;
    const order::Relation& get() const {
        if (points) return *points;
        return *stored;
    }
};
Rel relation_of(const py::object& o) {
    Rel r;
    if (py::isinstance<order::EmbeddedPoints>(o)) {
        r.points = o.cast<std::shared_ptr<order::EmbeddedPoints>>();
        return r;
    }
    const auto m = o.cast<std::shared_ptr<MatrixBase>>();
    r.stored = order::StoredBits::of(*m);
    if (!r.stored) throw std::invalid_argument("_order_family: a bool matrix (stored bits) or _EmbeddedPoints");
    return r;
}

}  // namespace

void bind_order(py::module_& m) {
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
        .def_property_readonly("has_chart", [](const order::EmbeddedPoints& p) { return p.dominance() != nullptr; });

    // The row test of a space on n points (a row per point): point i against [j0, j1), as the
    // earlier point or the later one; the words, LSB first.
    m.def(
        "_row_test",
        [](const std::shared_ptr<CausalSpacetime>& space, const F64& pts, uint64_t i, uint64_t j0, uint64_t j1,
           bool later) {
            const uint64_t d = static_cast<uint64_t>(space->dimension()), n = static_cast<uint64_t>(pts.shape(0));
            if (i >= n || j0 > j1 || j1 > n) throw std::out_of_range("_row_test: indices out of range");
            const std::vector<double> c = coordinate_major(pts, d);
            py::array_t<uint64_t> out(static_cast<py::ssize_t>((j1 - j0 + 63) / 64));
            space->row_test(c.data(), n, i, j0, j1, later, out.mutable_data());
            return out;
        },
        py::arg("space"), py::arg("points"), py::arg("i"), py::arg("j0"), py::arg("j1"), py::arg("later"));

    // One family on one representation. family: "product" (x: n or n x w float64; transposed;
    // one_digit), "closure" (x, sign, one_digit), "product_int" (x: int64), "count_product" (x:
    // bool), "relation_count", "chain_ranks", "links", "materialise" (the row words of the result, the
// triangle layout).
    m.def(
        "_order_family",
        [](const py::object& rel, const std::string& family, const py::object& x, bool transposed, int sign,
           bool one_digit) -> py::object {
            const Rel r = relation_of(rel);
            const order::Relation& R = r.get();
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
                std::vector<uint64_t> bits((nx + 63) / 64 + 1, 0);
                for (uint64_t k = 0; k < nx; ++k)
                    if (a.data()[k]) bits[k / 64] |= uint64_t{1} << (k % 64);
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
            if (family == "links" || family == "materialise") {
                std::unique_ptr<TriangularMatrix<bool>> L;
                {
                    py::gil_scoped_release nogil;
                    L = family == "links" ? order::links(R) : order::materialise(R);
                }
                const uint64_t n = L->rows();
                const uint64_t words = n < 2 ? 0 : (L->get_row_offset(n - 1) + (L->row_bits(n - 1) + 63) / 64 * 8) / 8;
                py::array_t<uint64_t> y(static_cast<py::ssize_t>(words));
                if (words) std::memcpy(y.mutable_data(), L->require_mapper()->get_data(), words * 8);
                return y;
            }
            throw std::invalid_argument("_order_family: no family '" + family + "'");
        },
        py::arg("relation"), py::arg("family"), py::arg("x") = py::none(), py::arg("transposed") = false,
        py::arg("sign") = 1, py::arg("one_digit") = false);
}
