#include "bindings_common.hpp"

#include "pycauset/causet/Spacetime.hpp"
#include "pycauset/causet/Sprinkler.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace pycauset;

// Causal-set sprinkling (R1: the Minkowski diamond in any dimension). The rest of the
// spacetime library is parked in experimental/physics.
void bind_causet_classes(py::module_& m) {
    m.attr("_SAMPLER_VERSION") = Sprinkler::kVersion;  // saved files record it (provenance.py)
    py::class_<CausalSpacetime, std::shared_ptr<CausalSpacetime>>(m, "_CausalSpacetime");

    py::class_<MinkowskiDiamond, CausalSpacetime, std::shared_ptr<MinkowskiDiamond>>(m, "_MinkowskiDiamond")
        .def(py::init<int>(), py::arg("dimension"))
        .def("dimension", &MinkowskiDiamond::dimension)
        .def("volume", &MinkowskiDiamond::volume)
        .def("log_volume", &MinkowskiDiamond::log_volume)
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
}
