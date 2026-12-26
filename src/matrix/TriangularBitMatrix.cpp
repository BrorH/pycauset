#include <cstring>
#include "pycauset/core/BitWords.hpp"
#include "pycauset/math/RawRows.hpp"
#include "pycauset/core/Stored.hpp"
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
    uint64_t size_in_bytes = init_layout(1, kRowAlignmentBits);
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
    
    uint64_t size_in_bytes = init_layout(1, kRowAlignmentBits);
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
    set_many(Targets{{&i, 1}, {&j, 1}}, &value, 0);
}

void TriangularMatrix<bool>::set_many(const Targets& targets, const bool* values, size_t step) {
    const bool t = is_transposed();
    const char* outside = has_diagonal_ ? "Upper triangular" : "Strictly upper triangular";
    const bool run = !t && targets.column_run();
    size_t inside = 0;
    if (run) {  // (each row: the values before its first stored column must be zeros)
        const uint64_t c0 = targets.cols.front(), nc = targets.cols.size();
        if (c0 + nc > cols()) throw std::out_of_range("Index out of bounds");
        for (size_t a = 0; a < targets.rows.size(); ++a) {
            const uint64_t i = targets.rows[a];
            if (i >= rows()) throw std::out_of_range("Index out of bounds");
            const uint64_t below = std::min(c0 + nc, std::max(c0, first_col(i))) - c0;
            inside += nc - below;
            const bool* v = values + a * nc * step;
            for (uint64_t q = 0; q < (step ? below : std::min<uint64_t>(below, 1)); ++q)
                if (v[q]) throw std::invalid_argument(outside);
        }
    } else {
        targets.each([&](size_t k, uint64_t i, uint64_t j) {
            if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");
            if (t) std::swap(i, j);
            if (j >= first_col(i)) ++inside;
            else if (values[k * step]) throw std::invalid_argument(outside);  // (a zero there is what is there)
        });
    }
    if (inside == 0) return;
    ensure_unique();
    auto* base = static_cast<char*>(require_mapper()->get_data(PYCAUSET_RAW));
    if (run) {
        // A slice of columns: each row's stored part packed 64 values to a word (8 bytes to 8
        // bits by one multiply: byte q of v lands in bit 56 + q of v * 0x0102040810204080) and
        // merged into the row's words. (A bit at a time, C[0:1000, :] = blk at n = 8000 took 23
        // ms, a dense bool matrix 1.)
        const uint64_t c0 = targets.cols.front(), nc = targets.cols.size();
        for (size_t a = 0; a < targets.rows.size(); ++a) {
            const uint64_t i = targets.rows[a], f = first_col(i), j0 = std::max(c0, f);
            if (j0 >= c0 + nc) continue;
            auto* w = reinterpret_cast<uint64_t*>(base + layout_->row_offsets[i]);
            const bool* v = values + (a * nc + (j0 - c0)) * step;
            for (uint64_t b = j0 - f, end = c0 + nc - f; b < end;) {
                const uint64_t m = std::min<uint64_t>(64, end - b);
                uint64_t word = 0;
                if (step == 0) {
                    word = v[0] ? ~uint64_t{0} : 0;
                } else {
                    uint64_t q = 0;
                    for (; q + 8 <= m; q += 8) {
                        uint64_t x;
                        std::memcpy(&x, v + q, 8);
                        word |= ((x * 0x0102040810204080ULL) >> 56) << q;
                    }
                    for (; q < m; ++q) word |= static_cast<uint64_t>(v[q]) << q;
                    v += m;
                }
                const uint64_t mask = low_bits(m), sh = b % 64;
                word &= mask;
                w[b / 64] = (w[b / 64] & ~(mask << sh)) | (word << sh);
                if (sh && sh + m > 64) w[b / 64 + 1] = (w[b / 64 + 1] & ~(mask >> (64 - sh))) | (word >> (64 - sh));
                b += m;
            }
        }
        return;
    }
    targets.each([&](size_t k, uint64_t i, uint64_t j) {
        if (t) std::swap(i, j);
        const uint64_t f = first_col(i);
        if (j < f) return;
        const uint64_t b = j - f;
        uint64_t& w = reinterpret_cast<uint64_t*>(base + layout_->row_offsets[i])[b / 64];
        const uint64_t bit = uint64_t{1} << (b % 64);
        w = values[k * step] ? (w | bit) : (w & ~bit);
    });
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
    auto* base_ptr = static_cast<const char*>(require_mapper()->get_data(PYCAUSET_READ));
    const uint64_t* data_ptr = reinterpret_cast<const uint64_t*>(base_ptr + byte_offset);
    
    return (*data_ptr >> bit_index) & 1ULL;
}

double TriangularMatrix<bool>::element_as_double(uint64_t i, uint64_t j) const {
    if (i < rows() && j < cols()) {  // the empty triangle: a structural zero (ViewValue.hpp)
        const uint64_t r = is_transposed() ? j : i, c = is_transposed() ? i : j;
        if (c < first_col(r)) return 0.0;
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

std::unique_ptr<MatrixBase> TriangularMatrix<bool>::transpose() const {
    return transposed_clone();
}

void TriangularMatrix<bool>::fill_random(double density, std::optional<uint64_t> seed) {
    if (!(density >= 0.0 && density <= 1.0)) throw std::invalid_argument("p must be in [0, 1]");  // NaN too
    ensure_unique();

    // The seed used is recorded (as DenseMatrix.random does), so a run can be repeated.
    const uint64_t used = seed.has_value() ? *seed : static_cast<uint64_t>(std::random_device{}());
    std::mt19937_64 gen(used);
    set_seed(used);

    // Row by row in order (the generator's sequence), each row's words once through the shared
    // writer: a fresh file past the memory gets explicit writes of whole stripes.
    const uint64_t n = rows();
    const bool half = density == 0.5;  // fair coins 64 at a time; p = 0.50005 is not 0.5
    std::bernoulli_distribution dist(density);
    io::Stored out(*this, /*whole=*/true);
    io::Bits bits = out.bits();
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t row_len = (n - 1) - i;
        if (row_len == 0) continue;
        const uint64_t words = (row_len + 63) / 64;
        uint64_t* row = bits.get(i, 0, words);
        if (half) {
            // Density one half: every bit an independent fair coin, 64 at a time.
            for (uint64_t w = 0; w < words; ++w) row[w] = gen();
            row[words - 1] &= last_word_mask(row_len);
        } else {
            std::fill(row, row + words, uint64_t{0});
            for (uint64_t j = i + 1; j < n; ++j) {
                if (dist(gen)) {
                    const uint64_t bit = j - (i + 1);
                    row[bit / 64] |= (1ULL << (bit % 64));
                }
            }
        }
        bits.put(row, i, 0, words);
    }
    out.finish();
}

std::unique_ptr<MatrixBase> TriangularMatrix<bool>::multiply_scalar(double factor) const {
    auto out = std::make_unique<TriangularMatrix<bool>>(base_rows(), mapper_, has_diagonal_, layout_);
    out->set_scalar(compose_factors(scalar_, factor));
    out->set_seed(seed_);
    out->set_transposed(is_transposed());
    out->set_conjugated(is_conjugated());
    return out;
}







} // namespace pycauset
