#include "bindings_common.hpp"

#include "pycauset/causet/CoordinateOperator.hpp"
#include "pycauset/causet/Spacetime.hpp"
#include "pycauset/causet/Sprinkler.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/core/ParallelUtils.hpp"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <string>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace pycauset;

static std::shared_ptr<TriangularBitMatrix> sprinkle_to_tbm(
    const CausalSpacetime& spacetime,
    uint64_t n,
    uint64_t seed
) {
    // Ctrl-C: pycauset::interrupted, translated to the pending KeyboardInterrupt (bindings.cpp).
    // Watched (bindings_common.hpp): Ctrl-C through the operation's stop flag, which the
    // sprinkle checks (core::long_run_check_interrupt) while drawing and between rounds of rows,
    // and the progress line.
    std::unique_ptr<MatrixBase> base = released_and_watched(static_cast<double>(n) * static_cast<double>(n), [&] {
        return Sprinkler::sprinkle(spacetime, n, seed);
    });

    auto* tbm = dynamic_cast<TriangularBitMatrix*>(base.get());
    if (tbm == nullptr) {
        throw std::runtime_error("Sprinkler::sprinkle did not return a causal (bit triangular) matrix");
    }

    // Transfer ownership into shared_ptr<TriangularBitMatrix>
    std::unique_ptr<TriangularBitMatrix> typed(static_cast<TriangularBitMatrix*>(base.release()));
    return std::shared_ptr<TriangularBitMatrix>(typed.release());
}


// "causal" / "transpose" / "antisymmetric" / "symmetric" (OrderForm).
static OrderForm order_form(const std::string& form) {
    if (form == "causal") return OrderForm::Causal;
    if (form == "transpose") return OrderForm::Transpose;
    if (form == "antisymmetric") return OrderForm::Antisymmetric;
    if (form == "symmetric") return OrderForm::Symmetric;
    throw std::invalid_argument("form must be 'causal', 'transpose', 'antisymmetric' or 'symmetric', not '" + form + "'");
}

// Causal-set sprinkling (R1: the Minkowski diamond in any dimension). The rest of the
// spacetime library is parked in experimental/physics.
void bind_causet_classes(py::module_& m) {
    py::class_<CausalSpacetime, std::shared_ptr<CausalSpacetime>>(m, "_CausalSpacetime");

    py::class_<MinkowskiDiamond, CausalSpacetime, std::shared_ptr<MinkowskiDiamond>>(m, "_MinkowskiDiamond")
        .def(py::init<int>(), py::arg("dimension"))
        .def("dimension", &MinkowskiDiamond::dimension)
        .def("volume", &MinkowskiDiamond::volume)
        .def("causality", &MinkowskiDiamond::causality, py::arg("u"), py::arg("v"),
             "True when u is in the causal past of v.");

    m.def(
        "_sprinkle",
        [](const std::shared_ptr<CausalSpacetime>& spacetime, uint64_t n, uint64_t seed) {
            if (!spacetime) {
                throw std::invalid_argument("spacetime must not be None");
            }
            return std::shared_ptr<pycauset::MatrixBase>(sprinkle_to_tbm(*spacetime, n, seed));  // a TriangularMatrix
        },
        py::arg("spacetime"),
        py::arg("n"),
        py::arg("seed"));

    m.def(
        "_sprinkle_points",
        [](const std::shared_ptr<CausalSpacetime>& spacetime, uint64_t n, uint64_t seed) {
            if (!spacetime) throw std::invalid_argument("spacetime must not be None");
            const uint64_t d = static_cast<uint64_t>(spacetime->dimension());
            std::vector<double> pts = released_and_watched(static_cast<double>(n) * static_cast<double>(d), [&] {
                return Sprinkler::points(*spacetime, n, seed);
            });
            py::array_t<double> out(std::vector<py::ssize_t>{static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(d)});
            std::copy(pts.begin(), pts.end(), out.mutable_data());
            return out;
        },
        py::arg("spacetime"),
        py::arg("n"),
        py::arg("seed"),
        "The sprinkle's points in time order (n x d), without its causal matrix.");

    m.def(
        "_make_coordinates",
        [](const std::shared_ptr<CausalSpacetime>& spacetime,
           uint64_t n,
           uint64_t seed,
           const std::vector<uint64_t>& indices) {
            if (!spacetime) {
                throw std::invalid_argument("spacetime must not be None");
            }
            return Sprinkler::make_coordinates(*spacetime, n, seed, indices);
        },
        py::arg("spacetime"),
        py::arg("n"),
        py::arg("seed"),
        py::arg("indices"));

    // R2's causal sets computed from points (CoordinateOperator.hpp). Private while the
    // causal-set API that will hold them is designed (review/features/CAUSAL_SETS_R2.md).
    using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
    py::class_<PointsOrder, std::shared_ptr<PointsOrder>>(m, "_PointsOrder")
        .def("__len__", &PointsOrder::size)
        .def("precedes", [](const PointsOrder& o, uint64_t i, uint64_t j) {
            if (i >= o.size() || j >= o.size()) throw py::index_error("element out of range");
            return o.precedes(i, j);
        }, py::arg("i"), py::arg("j"))
        .def("multiply", [](const PointsOrder& o, Arr x, const std::string& form) {
            const OrderForm f = order_form(form);
            const bool vec = x.ndim() == 1;
            if ((x.ndim() != 1 && x.ndim() != 2) || static_cast<uint64_t>(x.shape(0)) != o.size())
                throw std::invalid_argument("x must be n or n x w");
            const uint64_t w = vec ? 1 : static_cast<uint64_t>(x.shape(1));
            Arr y(vec ? std::vector<py::ssize_t>{x.shape(0)} : std::vector<py::ssize_t>{x.shape(0), x.shape(1)});
            const double* xp = x.data();
            double* yp = y.mutable_data();
            {
                py::gil_scoped_release release;
                o.multiply(f, xp, w, yp);
            }
            return y;
        }, py::arg("x"), py::arg("form") = "causal")
        .def("eigvals", [](const PointsOrder& o, int k, const std::string& form, int m, double tol) {
            const OrderForm f = order_form(form);
            if (f != OrderForm::Antisymmetric && f != OrderForm::Symmetric)
                throw std::invalid_argument("eigvals: form must be 'antisymmetric' or 'symmetric'");
            const OrderOperator op(o, f);
            py::gil_scoped_release release;
            return block_operator_eigvals(op, f == OrderForm::Antisymmetric, k, m, tol, "eigvals");
        }, py::arg("k"), py::arg("form") = "antisymmetric", py::arg("m") = 0, py::arg("tol") = 1e-10);

    py::class_<LightConeOrder2D, PointsOrder, std::shared_ptr<LightConeOrder2D>>(m, "_LightConeOrder2D")
        .def(py::init([](Arr t, Arr x) {
                 if (t.ndim() != 1 || x.ndim() != 1 || t.shape(0) != x.shape(0))
                     throw std::invalid_argument("t and x must be 1-D arrays of the same length");
                 return std::make_shared<LightConeOrder2D>(t.data(), x.data(), static_cast<uint64_t>(t.shape(0)));
             }),
             py::arg("t"), py::arg("x"));

    py::class_<MinkowskiPointsOrder, PointsOrder, std::shared_ptr<MinkowskiPointsOrder>>(m, "_MinkowskiPointsOrder")
        .def(py::init([](Arr points) {
                 if (points.ndim() != 2) throw std::invalid_argument("points must be n x d");
                 return std::make_shared<MinkowskiPointsOrder>(points.data(), static_cast<uint64_t>(points.shape(0)),
                                                               static_cast<int>(points.shape(1)));
             }),
             py::arg("points"));
}
