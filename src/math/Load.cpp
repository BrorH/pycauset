// An operand held in memory for a routine that works on all of it (math/Load.hpp).
#include "pycauset/math/Load.hpp"

#include <complex>
#include <cstring>

#include "pycauset/core/DTypeDispatch.hpp"
#include "pycauset/core/StoredRows.hpp"  // dense_rows
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/ViewRead.hpp"
#include "pycauset/order/RelationMatrix.hpp"

namespace pycauset {

namespace {
template <typename T>
uint64_t staging(const MatrixBase& a) {
    // (A relation not built yet has no bits to ask of before the plan that builds them.)
    if (!order::unbuilt(a) && (reads_stored<T>(a) || !(columns_by_bands<T>(a) || columns_by_bands<T>(*a.transpose())))) return 0;
    return std::min<uint64_t>(kLoadBand, a.rows() * a.cols() * sizeof(T));
}
}  // namespace

bool lies_as(const MatrixBase& a, DataType dt) {
    bool as = false;
    visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(dt, [&](auto tag) { as = reads_stored<typename decltype(tag)::type>(a); });
    return as;
}

uint64_t load_staging(const MatrixBase& a, DataType dt) {
    uint64_t bytes = 0;
    visit_dtype_in<float, double, std::complex<float>, std::complex<double>>(dt, [&](auto tag) { bytes = staging<typename decltype(tag)::type>(a); });
    return bytes;
}

// (Column-major a is row-major a^T: one set of routes for both orders, on the view whose rows are the lines.)
template <typename T>
void load_into(const MatrixBase& a, Order order, uint64_t ld, T* out) {
    const auto flipped = a.transpose();
    const MatrixBase& by_line = order == Order::Rows ? a : *flipped;
    const MatrixBase& across = order == Order::Rows ? *flipped : a;
    const uint64_t lines = by_line.rows(), width = by_line.cols();
    if (lines == 0 || width == 0) return;
    if (reads_stored<T>(across)) {
        io::dense_rows<T>(across, [&](uint64_t r0, uint64_t r1, const T* p) { transpose_into<T>(p, r1 - r0, lines, out + r0, ld); });
    } else {
        if (reads_stored<T>(by_line))
            io::dense_rows<T>(by_line, [&](uint64_t r0, uint64_t r1, const T* p) {
                std::memcpy(static_cast<void*>(out + r0 * width), p, (r1 - r0) * width * sizeof(T));
            });
        else read_columns<T>(across, 0, width, 0, lines, out, kLoadBand);
        // (Read line on line, then spread from the last one.)
        for (uint64_t k = lines; ld > width && k-- > 1;) std::memmove(static_cast<void*>(out + k * ld), out + k * width, width * sizeof(T));
    }
    for (uint64_t k = 0; ld > width && k < lines; ++k) std::fill(out + k * ld + width, out + (k + 1) * ld, T(0));
}

template <typename T>
core::InMemory<const T> load(const MatrixBase& a) {
    if (reads_stored<T>(a))
        if (const core::Ram<const T> own = core::InMemory<const T>::storage(a)) return core::InMemory<const T>(own);
    return core::InMemory<const T>(load_copy<T>(a, Order::Rows));
}

#define PYCAUSET_LOAD(T)                                                                                           \
    template void load_into<T>(const MatrixBase&, Order, uint64_t, T*);                                            \
    template core::InMemory<const T> load<T>(const MatrixBase&);
PYCAUSET_LOAD(float)
PYCAUSET_LOAD(double)
PYCAUSET_LOAD(std::complex<float>)
PYCAUSET_LOAD(std::complex<double>)
#undef PYCAUSET_LOAD

}  // namespace pycauset
