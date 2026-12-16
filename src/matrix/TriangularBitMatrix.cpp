#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include <stdexcept>
#include <bit>
#include <vector>
#include <algorithm>
#include <random>
#include <cmath>
#include <filesystem>
#include <memory>

namespace pycauset {

TriangularMatrix<bool>::TriangularMatrix(uint64_t n, const std::string& backing_file, bool has_diagonal)
    : TriangularMatrixBase(n, pycauset::Structure::TRIANGULAR, pycauset::DataType::BIT) {
    has_diagonal_ = has_diagonal;
    // Calculate offsets for bits (1 bit per element), aligned to 64 bits
    uint64_t size_in_bytes = init_layout(1, 64);
    initialize_storage(size_in_bytes, backing_file, "causal_matrix", 8, 
                      pycauset::Structure::TRIANGULAR, pycauset::DataType::BIT,
                      n, n);
}

TriangularMatrix<bool>::TriangularMatrix(uint64_t n, 
                                         const std::string& backing_file,
                                         size_t offset,
                                         uint64_t seed,
                                         std::complex<double> scalar,
                                         bool is_transposed,
                                         bool has_diagonal)
    : TriangularMatrixBase(n, pycauset::Structure::TRIANGULAR, pycauset::DataType::BIT) {
    has_diagonal_ = has_diagonal;
    
    uint64_t size_in_bytes = init_layout(1, 64);
    initialize_storage(size_in_bytes, backing_file, "", 8, 
                      pycauset::Structure::TRIANGULAR, pycauset::DataType::BIT,
                      n, n, offset, false);
    
    set_seed(seed);
    set_scalar(scalar);
    set_transposed(is_transposed);
}

TriangularMatrix<bool>::TriangularMatrix(uint64_t n, std::shared_ptr<MemoryMapper> mapper, bool has_diagonal,
                                         std::shared_ptr<const TriangularLayout> layout)
    : TriangularMatrixBase(n, std::move(mapper), pycauset::Structure::TRIANGULAR, pycauset::DataType::BIT) {
    has_diagonal_ = has_diagonal;
    // Calculate offsets for bits (1 bit per element), aligned to 64 bits
    init_layout(1, 64, std::move(layout));
}

std::unique_ptr<PersistentObject> TriangularMatrix<bool>::clone() const {
    auto out = std::make_unique<TriangularMatrix<bool>>(base_rows(), mapper_, has_diagonal_, layout_);
    out->set_scalar(get_scalar());
    out->set_conjugated(is_conjugated());
    out->set_transposed(is_transposed());
    out->set_seed(get_seed());
    out->set_view_origin(view_origin());
    out->set_view(logical_rows_, logical_cols_, row_offset_, col_offset_);
    return out;
}

void TriangularMatrix<bool>::set(uint64_t i, uint64_t j, bool value) {
    if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
    ensure_unique();
    if (is_transposed()) {
        std::swap(i, j);
    }
    if (j < first_col(i)) {
        if (!value) return;  // writing a zero outside the triangle is a no-op
        throw std::invalid_argument(has_diagonal_ ? "Upper triangular" : "Strictly upper triangular");
    }
    if (j >= cols()) throw std::out_of_range("Index out of bounds");

    uint64_t bit_offset = j - first_col(i);
    uint64_t word_index = bit_offset / 64;
    uint64_t bit_index = bit_offset % 64;

    uint64_t byte_offset = layout_->row_offsets[i] + word_index * 8;
    auto* base_ptr = static_cast<char*>(require_mapper()->get_data());
    uint64_t* data_ptr = reinterpret_cast<uint64_t*>(base_ptr + byte_offset);
    
    if (value) {
        *data_ptr |= (1ULL << bit_index);
    } else {
        *data_ptr &= ~(1ULL << bit_index);
    }

}

bool TriangularMatrix<bool>::get(uint64_t i, uint64_t j) const {
    if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
    if (is_transposed()) {
        std::swap(i, j);
    }
    if (j < first_col(i) || j >= cols()) return false;
    // The causal matrix of points whose bits are not built: the pair test (RelationMatrix.hpp).
    if (mapper_ && mapper_->is_pending())
        if (const auto r = order::pending_relation(*this)) return r->pair(i, j);

    uint64_t bit_offset = j - first_col(i);
    uint64_t word_index = bit_offset / 64;
    uint64_t bit_index = bit_offset % 64;

    uint64_t byte_offset = layout_->row_offsets[i] + word_index * 8;
    auto* base_ptr = static_cast<const char*>(require_mapper()->get_data());
    const uint64_t* data_ptr = reinterpret_cast<const uint64_t*>(base_ptr + byte_offset);
    
    return (*data_ptr >> bit_index) & 1ULL;
}

double TriangularMatrix<bool>::element_as_double(uint64_t i, uint64_t j) const {
    if (i < rows() && j < cols()) {  // the empty triangle: a structural zero (ViewValue.hpp)
        const uint64_t r = is_transposed() ? j : i, c = is_transposed() ? i : j;
        if (c < first_col(r)) return pycauset::structural_zero<bool>(scalar_, false).real();
    }
    return pycauset::view_value(get(i, j), scalar_, false).real();
}

std::unique_ptr<TriangularMatrix<bool>> TriangularMatrix<bool>::random(uint64_t n, double density,
                                                   const std::string& backing_file,
                                                   std::optional<uint64_t> seed) {
    auto mat = std::make_unique<TriangularMatrix<bool>>(n, backing_file);
    mat->fill_random(density, seed);
    return mat;
}

std::unique_ptr<MatrixBase> TriangularMatrix<bool>::transpose(const std::string& result_file) const {
    (void)result_file;
    return transposed_clone();
}

void TriangularMatrix<bool>::fill_random(double density, std::optional<uint64_t> seed) {
    if (!(density >= 0.0 && density <= 1.0)) throw std::invalid_argument("p must be in [0, 1]");  // NaN too
    ensure_unique();

    // The seed used is recorded (as DenseMatrix.random does), so a run can be repeated.
    const uint64_t used = seed.has_value() ? *seed : static_cast<uint64_t>(std::random_device{}());
    std::mt19937_64 gen(used);
    set_seed(used);

    // Writes rows through the storage's own mapping. Shared file pages are written back by the
    // kernel, so no windowed mapping is needed.
    char* const base = static_cast<char*>(require_mapper()->get_data());
    const uint64_t n = rows();
    const bool half = density == 0.5;  // fair coins 64 at a time; p = 0.50005 is not 0.5
    std::bernoulli_distribution dist(density);
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t row_len = (n - 1) - i;
        if (row_len == 0) continue;
        const uint64_t words = (row_len + 63) / 64;
        uint64_t* row = reinterpret_cast<uint64_t*>(base + get_row_offset(i));
        if (half) {
            // Density one half: every bit an independent fair coin, 64 at a time.
            for (uint64_t w = 0; w < words; ++w) row[w] = gen();
            if (const uint64_t valid = row_len % 64) row[words - 1] &= (1ULL << valid) - 1;
        } else {
            std::fill(row, row + words, uint64_t{0});
            for (uint64_t j = i + 1; j < n; ++j) {
                if (dist(gen)) {
                    const uint64_t bit = j - (i + 1);
                    row[bit / 64] |= (1ULL << (bit % 64));
                }
            }
        }
    }
}

std::unique_ptr<MatrixBase> TriangularMatrix<bool>::multiply_scalar(double factor, const std::string& result_file) const {
    (void)result_file;
    auto out = std::make_unique<TriangularMatrix<bool>>(base_rows(), mapper_, has_diagonal_, layout_);
    out->set_scalar(compose_factors(scalar_, factor));
    out->set_seed(seed_);
    out->set_transposed(is_transposed());
    out->set_conjugated(is_conjugated());
    return out;
}







} // namespace pycauset
