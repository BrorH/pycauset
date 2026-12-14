#include "bindings_common.hpp"

#include "pycauset/causet/Spacetime.hpp"
#include "pycauset/causet/Sprinkler.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/core/ParallelUtils.hpp"

#include <cstdint>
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

    py::class_<ConformalDiamond, MinkowskiDiamond, std::shared_ptr<ConformalDiamond>>(m, "_ConformalDiamond")
        .def(py::init<int, double, double, double, double>(), py::arg("dimension"), py::arg("q"), py::arg("c"),
             py::arg("eta0"), py::arg("eta1"))
        .def("volume", &ConformalDiamond::volume)
        .def("omega", &ConformalDiamond::omega, py::arg("eta"));

    py::class_<DominanceCube, CausalSpacetime, std::shared_ptr<DominanceCube>>(m, "_DominanceCube")
        .def(py::init<int>(), py::arg("k"))
        .def("dimension", &DominanceCube::dimension)
        .def("volume", &DominanceCube::volume)
        .def("causality", &DominanceCube::causality, py::arg("u"), py::arg("v"),
             "True when every coordinate of v is larger than u's.");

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
}
