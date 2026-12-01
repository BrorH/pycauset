// Typed readers for every matrix class with the view applied once (review PLAN N.2): the
// shared entry points. The readers themselves (templates over the wide type) are in
// ViewReadKernels.hpp, compiled once per wide type in ViewRead{Int64,Float64,Complex128}.cpp.
#include "pycauset/math/ViewRead.hpp"
#include "ViewReadKernels.hpp"  // typed_readable (the readers are compiled per wide type)

#include <complex>
#include <memory>
#include <string>

#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/matrix/DenseMatrix.hpp"

namespace pycauset {
namespace {

template <typename W>
std::unique_ptr<MatrixBase> read_as(const MatrixBase& a) {
    if (!typed_readable(a)) return nullptr;
    std::unique_ptr<DenseMatrix<W>> out;
    {
        UninitializedStorage u;  // read_rows writes every element
        out = std::make_unique<DenseMatrix<W>>(a.rows(), a.cols(), std::string());
    }
    read_rows(a, 0, a.rows(), out->data());
    return out;
}

}  // namespace

uint64_t diagonal_length(uint64_t rows, uint64_t cols, int64_t k) {
    if (k >= 0) return static_cast<uint64_t>(k) >= cols ? 0 : std::min(rows, cols - static_cast<uint64_t>(k));
    const uint64_t m = static_cast<uint64_t>(-(k + 1)) + 1;  // |k| without overflow at INT64_MIN
    return m >= rows ? 0 : std::min(rows - m, cols);
}

std::unique_ptr<MatrixBase> read_wide(const MatrixBase& a, WideKind kind) {
    switch (kind) {
        case WideKind::Int64: return read_as<int64_t>(a);
        case WideKind::Float64: return read_as<double>(a);
        case WideKind::Complex128: return read_as<std::complex<double>>(a);
    }
    return nullptr;
}

bool rows_readable(const MatrixBase& a) { return typed_readable(a); }


}  // namespace pycauset
