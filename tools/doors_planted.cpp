// Compiled by tools/check_doors.py for its messages only, never built: one way around a shared layer for
// each kind of door, each of which the compiler must report, and a control, of which it must report nothing.
#include "../src/math/Values.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/IOAccelerator.hpp"
#include "pycauset/core/MemoryBudget.hpp"
#include "pycauset/core/MemoryPlan.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/math/ScalarOps.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"
#include "pycauset/order/Relation.hpp"

namespace pycauset {

void planted_raw_write(DenseMatrix<double>& m, key::Raw k) { m.data(k)[0] = 1.0; }
double planted_raw_read(const DenseMatrix<double>& m, key::Read k) { return m.data(k)[0]; }
double planted_element(const MatrixBase& a, key::Element k) {
    double s = 0;
    for (uint64_t i = 0; i < a.rows(); ++i)
        for (uint64_t j = 0; j < a.cols(); ++j) s += a.get_element_as_double(i, j, k);
    return s;
}
// (through a template and a dependent type: the element's class is known only where it is made)
template <typename M>
double planted_through_a_template(const M& m, key::Element k) {
    return static_cast<double>(m.get(0, 0, k));
}
template double planted_through_a_template(const DenseMatrix<float>&, key::Element);
const char* planted_layout(const access::Layout& L) { return L.at(0, 0); }
void planted_reader(const MatrixBase& a, double* out) { read_rows(a, 0, 1, out); }
uint64_t planted_reader_class(const values::Reader<double>& r) { return sizeof(r); }
void planted_loop(double* x, size_t n) {
    ParallelFor(0, n, [&](size_t i) { x[i] = 0; });
}
bool planted_grid(const MatrixBase& a) { return block::grid_of(a) != nullptr; }
bool planted_destination() { return core::Destination::open(); }
bool planted_pending(const MemoryMapper& m) { return m.is_pending(); }
bool planted_check(const MatrixBase& a) { return has_exact_structure(a, Structure::SYMMETRIC); }
bool planted_order(const order::Relation& r) { return r.sparse() != nullptr; }
void planted_hint(const void* p) { core::read_soon(p, 1); }
bool planted_write_behind(const void* p) { return core::write_behind_tracks(p); }
bool planted_placement(const MatrixBase& a) { return a.is_file_backed(); }
bool planted_budget(uint64_t bytes) { return core::budget::fits(bytes); }
void planted_plan(const core::Cost& cost) { const core::Plan plan(cost); }
void planted_step(uint64_t bytes) { const core::Plan held = core::Plan::step("planted", 0, bytes, bytes); }

uint64_t control(const MatrixBase& a) { return a.is_transposed() ? a.cols() : a.rows() * a.cols(); }

}  // namespace pycauset
