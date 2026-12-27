#include "pycauset/math/RawRows.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/math/ViewValue.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include <stdexcept>
#include <bit>
#include <vector>
#include <algorithm>
#include <random>
#include <cmath>
#include <cstring>
#include <memory>

namespace pycauset {

void DenseMatrix<bool>::calculate_stride() { stride_bytes_ = stride_for(base_cols()); }

DenseMatrix<bool>::DenseMatrix(uint64_t n, const std::string& backing_file)
    : DenseMatrix(n, n, backing_file) {}

DenseMatrix<bool>::DenseMatrix(uint64_t rows, uint64_t cols, const std::string& backing_file)
    : DenseMatrixBase(rows, cols, pycauset::Structure::DENSE, pycauset::DataType::BIT) {
    calculate_stride();
    const uint64_t size_in_bytes = base_rows() * stride_bytes_;

    initialize_storage(size_in_bytes,
                       backing_file,
                       "dense_bit_matrix",
                       8,
                       pycauset::Structure::DENSE,
                       pycauset::DataType::BIT,
                       rows,
                       cols);
}

DenseMatrix<bool>::DenseMatrix(uint64_t n, 
                               const std::string& backing_file,
                               size_t offset,
                               uint64_t seed,
                               std::complex<double> scalar,
                               bool is_transposed)
    : DenseMatrix(n, n, backing_file, offset, seed, scalar, is_transposed) {}

DenseMatrix<bool>::DenseMatrix(uint64_t rows,
                               uint64_t cols,
                               const std::string& backing_file,
                               size_t offset,
                               uint64_t seed,
                               std::complex<double> scalar,
                               bool is_transposed)
    : DenseMatrixBase(rows, cols, pycauset::Structure::DENSE, pycauset::DataType::BIT) {
    calculate_stride();
    const uint64_t size_in_bytes = base_rows() * stride_bytes_;

    initialize_storage(size_in_bytes,
                       backing_file,
                       "",
                       8,
                       pycauset::Structure::DENSE,
                       pycauset::DataType::BIT,
                       rows,
                       cols,
                       offset,
                       false);

    set_seed(seed);
    set_scalar(scalar);
    set_transposed(is_transposed);
}

DenseMatrix<bool>::DenseMatrix(uint64_t n, std::shared_ptr<MemoryMapper> mapper)
    : DenseMatrix(n, n, std::move(mapper)) {}

DenseMatrix<bool>::DenseMatrix(uint64_t rows, uint64_t cols, std::shared_ptr<MemoryMapper> mapper)
    : DenseMatrixBase(rows, cols, std::move(mapper), pycauset::Structure::DENSE, pycauset::DataType::BIT) {
    calculate_stride();
}

void DenseMatrix<bool>::fill(bool value) {
    if (is_subview()) ensure_unique(); else ensure_unique_whole();
    set_conjugated(false);  // conj of real values is a no-op flag; the fill replaces them
    // Every stored word through the sink (core/Stored.hpp): a row's words past its last column
    // stay zero (padding to the end of the 64-byte row: kernels that count whole words rely on it).
    const uint64_t words_per_row = stride_bytes_ / 8, used = words_of(base_cols());
    const uint64_t last = last_word_mask(base_cols());
    if (is_subview()) {  // (a window's own storage: not written whole)
        for (uint64_t i = 0; i < rows(); ++i)
            for (uint64_t j = 0; j < cols(); ++j) set(i, j, value);
        return;
    }
    io::write_whole(*this, 8, [&](char* p, uint64_t pos, uint64_t len) {
        uint64_t k = (pos / 8) % words_per_row;  // (the word's index in its row)
        for (uint64_t q = 0, e = len / 8; q < e; ++q, p += 8) {
            const uint64_t w = !value || k >= used ? 0 : k + 1 == used ? last : ~uint64_t{0};
            std::memcpy(p, &w, 8);
            if (++k == words_per_row) k = 0;
        }
    });
}

void DenseMatrix<bool>::set(uint64_t i, uint64_t j, bool value) {
    ensure_unique();
    if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");

    if (is_transposed()) {
        std::swap(i, j);
    }
    i += row_offset();  // a window (windowed_clone): the offsets are stored indices
    j += col_offset();

    uint64_t word_index = j / 64;
    uint64_t bit_index = j % 64;

    uint64_t byte_offset = i * stride_bytes_ + word_index * 8;
    auto* base_ptr = static_cast<char*>(require_mapper()->get_data(PYCAUSET_RAW));
    uint64_t* data_ptr = reinterpret_cast<uint64_t*>(base_ptr + byte_offset);
    
    if (value) {
        *data_ptr |= (1ULL << bit_index);
    } else {
        *data_ptr &= ~(1ULL << bit_index);
    }

}

bool DenseMatrix<bool>::get(uint64_t i, uint64_t j) const {
    if (i >= rows() || j >= cols()) throw std::out_of_range("Index out of bounds");

    if (is_transposed()) {
        std::swap(i, j);
    }
    i += row_offset();  // a window (windowed_clone): the offsets are stored indices
    j += col_offset();

    uint64_t word_index = j / 64;
    uint64_t bit_index = j % 64;

    uint64_t byte_offset = i * stride_bytes_ + word_index * 8;
    auto* base_ptr = static_cast<const char*>(require_mapper()->get_data(PYCAUSET_READ));
    const uint64_t* data_ptr = reinterpret_cast<const uint64_t*>(base_ptr + byte_offset);
    
    return (*data_ptr >> bit_index) & 1ULL;
}

double DenseMatrix<bool>::element_as_double(uint64_t i, uint64_t j) const {
    return pycauset::view_value(get(i, j), scalar_, false).real();  // False * -1.0 is -0.0
}

std::unique_ptr<MatrixBase> DenseMatrix<bool>::multiply_scalar(double factor) const {
    return scaled_clone(factor);
}

std::unique_ptr<MatrixBase> DenseMatrix<bool>::transpose() const {
    return transposed_clone();
}

std::unique_ptr<DenseMatrix<bool>> DenseMatrix<bool>::random(uint64_t rows, uint64_t cols, double density,
                                            const std::string& backing_file,
                                            std::optional<uint64_t> seed) {
    auto mat = std::make_unique<DenseMatrix<bool>>(rows, cols, backing_file);
    mat->fill_random(density, seed);
    return mat;
}

void DenseMatrix<bool>::fill_random(double density, std::optional<uint64_t> seed) {
    if (!(density >= 0.0 && density <= 1.0)) throw std::invalid_argument("p must be in [0, 1]");  // NaN too
    std::mt19937_64 gen;
    if (seed) {
        gen.seed(*seed);
        this->set_seed(*seed);
    } else {
        std::random_device rd;
        uint64_t s = rd();
        gen.seed(s);
        this->set_seed(s);
    }

    // Row by row in the generator's order, each row's words once through the shared writer.
    std::bernoulli_distribution d(density);
    const uint64_t r = rows();
    const uint64_t c = cols();
    if (r == 0 || c == 0) return;
    ensure_unique();
    io::Stored out(*this, /*whole=*/true);
    io::Bits bits = out.bits();
    const uint64_t words = words_of(c);
    for (uint64_t i = 0; i < r; ++i) {
        uint64_t* row = bits.get(i, 0, words);
        std::fill(row, row + words, uint64_t{0});
        for (uint64_t j = 0; j < c; ++j)
            if (d(gen)) set_bit(row, j);
        bits.put(row, i, 0, words);
    }
    out.finish();
}




} // namespace pycauset
