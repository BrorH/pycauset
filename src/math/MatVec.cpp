// Matrix-vector and vector-matrix products, the outer product and the block products of the solvers.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/order/RelationMatrix.hpp"
#include "LinearAlgebraShared.hpp"
#include "pycauset/math/DtypeRules.hpp"
#include "Values.hpp"
#include "../compute/ooc/Panels.hpp"  // kPanelBytes

namespace pycauset {

// Outer product, NumPy's outer: out[i, j] = a[i] * b[j] for vectors of any lengths n and m, in
// NumPy's multiply dtype (integers wrap; bool is logical and). Normaliser: each vector as a
// dense 1 x len row in the computation dtype (as_row_matrix + convert: every dtype and view).
// Kernel: one loop per element type; bool copies b's packed row into each row where a[i] is
// set. float16 / complex32 are computed in float32 / complex64 (a product of two float16 is
// exact there) and rounded once.
std::unique_ptr<MatrixBase> outer_product(const VectorBase& a, const VectorBase& b) {
    const uint64_t n = a.size(), m = b.size();
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool mixed = (da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da));
    DataType r = mixed ? DataType::INT64 : promotion::resolve(promotion::BinaryOp::ElementwiseMultiply, da, db).result_dtype;
    // Value bounds: the interval of a[i] * b[j] chooses an integer result's dtype; the
    // kernel below is exact when the operands convert to it without wrapping, otherwise each
    // element is computed in 128 bits and checked (it must not wrap: int8 100 * 100 is not 16).
    if (const auto plan = n && m ? int_plan(a, b, r, range_mul) : std::nullopt) {
        r = plan->dt;
        if (!plan->fast) {
            const auto x = int_values(a), y = int_values(b);
            const bool ua = da == DataType::UINT64, ub = db == DataType::UINT64;
            auto out = ObjectFactory::create_matrix(n, m, r, Structure::DENSE);
            debug_trace::set_last("cpu.outer.int_checked");
            for (uint64_t i = 0; i < n; ++i)
                for (uint64_t j = 0; j < m; ++j) store_checked(*out, i * m + j, int_at(x, ua, i) * int_at(y, ub, j));
            return out;
        }
    }
    const DataType c = promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    // A bool result has bool operands: convert keeps their packed bits.
    auto row = [c](const VectorBase& v) { return convert(*as_row_matrix(v), c); };
    auto ra = row(a);
    auto rb = row(b);
    std::unique_ptr<MatrixBase> out;
    {
        // Every element is written below (bool: only the rows where a[i] is set; zeroed there).
        std::optional<UninitializedStorage> u;
        if (c != DataType::BIT) u.emplace();
        out = ObjectFactory::create_matrix(n, m, c, Structure::DENSE);
    }
    debug_trace::set_last("cpu.outer");
    if (c == DataType::BIT) {
        auto& o = static_cast<DenseMatrix<bool>&>(*out);
        const auto& x = static_cast<const DenseMatrix<bool>&>(*ra);
        const auto& y = static_cast<const DenseMatrix<bool>&>(*rb);
        const uint64_t words = o.stride_bytes() / 8;  // same column count: same row stride as y
        uint64_t* dst = o.data();
        const uint64_t* src = y.data();
        ParallelFor(0, n, [&](size_t i) {
            if (x.get(0, i)) std::copy(src, src + words, dst + i * words);
        });
        return out;
    }
    visit_dtype(c, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (values::is_compute_v<T>) {
            const T* x = static_cast<const DenseMatrix<T>&>(*ra).data();
            const T* y = static_cast<const DenseMatrix<T>&>(*rb).data();
            T* z = static_cast<DenseMatrix<T>&>(*out).data();
            // Integers: the value bounds chose a dtype that holds every product (int_plan's fast
            // case), so a plain product in it vectorizes (the wrapping functor did not: uint8
            // outer at n = 1024 0.26 ms, NumPy 0.07).
            ParallelFor(0, n, [&](size_t i) {
                const T xi = x[i];
                T* __restrict zi = z + i * m;
                for (uint64_t j = 0; j < m; ++j) zi[j] = static_cast<T>(xi * y[j]);
            });
            return;
        }
        throw std::logic_error(std::string("outer: no kernel for ") + dtype_name(c));
    });
    if (c != r) return convert(*out, r, Keep::Structure);
    return out;
}

static std::unique_ptr<VectorBase> int_matvec_exact(const MatrixBase& m, const VectorBase& v, DataType r);

namespace {
// S x for a bool symmetric S (one 0 / 1 byte per stored upper element) and a bool x: the upper
// triangle U (diagonal included) packed into bits, then S x = U x + U^T x - diag(S) x through the
// bit kernels' popcounts (no mirror into a dense bit matrix, whose packing and 64 x 64
// transposes cost more).
static std::unique_ptr<VectorBase> bool_symmetric_counts(const SymmetricMatrix<bool>& sb, const VectorBase& v,
                                                         DataType rd) {
    const uint64_t* x = cls::data<bool>(v);  // the packed words of a bool vector
    if (!x || !is_int_dtype(rd) || v.get_scalar() != std::complex<double>(1.0, 0.0)) return nullptr;
    const uint64_t n = sb.rows();
    auto U = std::make_unique<TriangularMatrix<bool>>(n, std::string(), true);
    // (math/Access.hpp: S's rows of 0 / 1 bytes, U's of bits, both from column i.)
    const access::Layout S = access::layout_of(sb);
    const access::Layout B = access::packed_layout(*U, 0, U->data(), U->require_mapper()->get_data_size(), false);
    {
        ParallelFor(0, n, [&](size_t i) {
            const auto* r = reinterpret_cast<const uint8_t*>(S.stored_row(i).ptr);  // columns i .., one 0 / 1 byte each
            auto* w = reinterpret_cast<uint64_t*>(const_cast<char*>(B.stored_row(i).ptr));
            const uint64_t len = n - i;
            uint64_t k = 0, q = 0;
            for (; k + 64 <= len; k += 64, ++q) {  // 8 bytes to 8 bits by one multiply (Conversions.cpp)
                uint64_t word = 0;
                for (uint64_t b = 0; b < 8; ++b) {
                    uint64_t x;
                    std::memcpy(&x, r + k + 8 * b, 8);
                    word |= ((x * 0x0102040810204080ULL) >> 56) << (8 * b);
                }
                w[q] = word;
            }
            if (k < len) {
                uint64_t word = 0;
                for (uint64_t b = 0; k + b < len; ++b) word |= static_cast<uint64_t>(r[k + b] != 0) << b;
                w[q] = word;
            }
        });
    }
    auto up = std::make_unique<DenseVector<int64_t>>(n, std::string());
    auto down = std::make_unique<DenseVector<int64_t>>(n, std::string());
    cpu::matrix_vector_multiply(*U, v, *up);
    cpu::matrix_vector_multiply(*U->transposed_clone(), v, *down);
    int64_t* y = up->data();
    const int64_t* z = down->data();
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t diag = *reinterpret_cast<const uint64_t*>(B.stored_row(i).ptr) & 1;  // bit 0: (i, i)
        y[i] += z[i] - static_cast<int64_t>(diag & (x[i / 64] >> (i % 64)));
    }
    debug_trace::set_last("cpu.matvec.bool_symmetric");
    if (rd == DataType::INT64) return up;
    return as_vector(convert(*as_row_matrix(*up), rd), false);
}

std::unique_ptr<VectorBase> bit_matvec_rule(const MatrixBase& m0, const VectorBase& v, DataType rd);

// Bits times int64 / uint64 values whose sums may pass int64 (bit_matvec_rule): two passes of the
// int64 bit kernel over the halves of x, joined in 128 bits, then checked against the dtype the
// product rule picks (OverflowError past it, as int_matvec_exact). Null: not this case.
static std::unique_ptr<VectorBase> bit_int_halves_matvec(const MatrixBase& m0, const VectorBase& v, DataType rd) {
    const DataType vd = v.get_data_type();
    if ((vd != DataType::INT64 && vd != DataType::UINT64) || m0.cols() >= (uint64_t{1} << 31) || m0.rows() == 0 ||
        m0.cols() == 0)
        return nullptr;
    // Bit storage only (the passes are the bit kernel's): a bool identity or diagonal has no bit
    // kernel, and its null pass would be read (a segfault at |x| >= 2^62).
    if (!cls::plain_bits(m0) || m0.is_subview() || m0.get_scalar() != std::complex<double>(1.0, 0.0)) return nullptr;
    const auto ra = int_range(m0), rb = int_range(v);
    if (!ra || !rb || ra->lo < 0 || ra->hi > 1) return nullptr;
    const DataType target = product_int_dtype(*ra, *rb, m0.cols(), rd);
    if (!is_int_dtype(target)) return nullptr;
    const uint64_t n = v.size();
    std::vector<int64_t> x(n);
    read_rows(*as_row_matrix(v), 0, 1, x.data());
    const bool ux = vd == DataType::UINT64;
    DenseVector<int64_t> lo(n, std::string()), hi(n, std::string());
    for (uint64_t j = 0; j < n; ++j) {
        const uint64_t bits = static_cast<uint64_t>(x[j]);
        lo.data()[j] = static_cast<int64_t>(bits & 0xFFFFFFFFull);
        hi.data()[j] = ux ? static_cast<int64_t>(bits >> 32) : (x[j] >> 32);  // floor: x = hi 2^32 + lo
    }
    auto pass = [&](const DenseVector<int64_t>& part) -> std::vector<int64_t> {
        auto y = bit_matvec_rule(m0, part, DataType::INT64);
        if (!y) throw std::logic_error("matmul: the bit kernel declined a bit matrix");
        std::vector<int64_t> out(y->size());
        if (!out.empty()) read_rows(*as_row_matrix(*y), 0, 1, out.data());
        return out;
    };
    const std::vector<int64_t> ylo = pass(lo), yhi = pass(hi);
    const uint64_t rows = ylo.size();
    auto out = ObjectFactory::create_vector(rows, target, Structure::VECTOR, "");
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_int) {
            T* o = static_cast<DenseVector<T>&>(*out).data();
            for (uint64_t i = 0; i < rows; ++i) {
                const int128 value = int128{yhi[i]} * (int128{1} << 32) + int128{ylo[i]};
                if (bounded_int_dtype(IntRange{value, value}, target) != target)
                    throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                o[i] = static_cast<T>(value);
            }
        }
    });
    debug_trace::set_last("cpu.matvec.bit_int_halves");
    return out;
}

// Structure rule for matrix-vector products: a bit matrix (dense or causal triangular, not a
// window, no scale) times a real vector whose result is int8..int64, uint8..uint32, float32 or
// float64 is summed over the packed bits (the CPU bit kernel), not after converting the
// n x n bits to the result dtype. nullptr when the rule does not apply.
std::unique_ptr<VectorBase> bit_matvec_rule(const MatrixBase& m0, const VectorBase& v, DataType rd) {
    // Bits times an integer vector whose sums may leave the vector's dtype (three ones times
    // int8 100): summing in `rd` would raise "Integer matmul overflow". The vector is
    // widened to the dtype the product's bound needs, as every other integer product is
    // (n values), and the sums are taken in that.
    if (m0.get_data_type() == DataType::BIT && is_int_dtype(v.get_data_type()) && is_int_dtype(rd)) {
        const auto ra = int_range(m0), rb = int_range(v);
        if (ra && rb && !bounded_int_dtype(range_scale(range_mul(*ra, *rb), m0.cols()), DataType::INT64)) {
            // Sums that may pass int64: x = hi 2^32 + lo with lo in [0, 2^32) and |hi| <= 2^32,
            // whose bit-kernel sums stay in int64 (fewer than 2^31 columns), joined in 128 bits
            // and checked. Reading the rows as int64 for 128-bit sums is more than ten times
            // slower at n = 150,000 than the int64 bit kernel.
            if (auto out = bit_int_halves_matvec(m0, v, rd)) return out;
            if (auto out = int_matvec_exact(m0, v, rd)) return out;
        }
        if (ra && rb) {
            const DataType target = product_int_dtype(*ra, *rb, m0.cols(), rd);
            if (target != rd && is_int_dtype(target) && target != v.get_data_type()) {
                const auto wide = as_vector(convert(*as_row_matrix(v), target), false);
                return bit_matvec_rule(m0, *wide, target);
            }
        }
    }
    // A bool symmetric matrix (C | C.T, one byte per stored element), plain.
    const bool bool_symmetric = m0.get_data_type() == DataType::BIT && m0.get_structure() == Structure::SYMMETRIC &&
                                !m0.is_subview() && m0.get_scalar() == std::complex<double>(1.0, 0.0) && m0.rows() > 0;
    if (bool_symmetric) {
        if (auto out = bool_symmetric_counts(cls::expect<SymmetricMatrix<bool>>(m0), v, rd)) return out;
    }
    // Float results: the packed kernel over its stored bytes (the structured rule below; written out
    // as dense bits first, a 4.2 GB file at 1.2x the memory took 9.7 s: catalog 592).
    if (bool_symmetric && (rd == DataType::FLOAT32 || rd == DataType::FLOAT64)) return nullptr;
    // Otherwise it is packed into dense bits first, O(n^2 / 8) (through the general product: 2.7 ms at n = 1024, NumPy 0.006).
    std::unique_ptr<MatrixBase> packed;
    const MatrixBase* mp = &m0;
    const bool rd_ok = rd == DataType::INT8 || rd == DataType::INT16 || rd == DataType::INT32 || rd == DataType::INT64 ||
                       rd == DataType::UINT8 || rd == DataType::UINT16 || rd == DataType::UINT32 ||
                       rd == DataType::FLOAT32 || rd == DataType::FLOAT64;
    if (rd_ok && bool_symmetric) {
        packed = convert(m0, DataType::BIT, Keep::Dense);
        mp = packed.get();
    }
    const MatrixBase& m = *mp;
    if (!cls::plain_bits(m) || !rd_ok || m.is_subview() || m.get_scalar() != std::complex<double>(1.0, 0.0) || m.rows() == 0) return nullptr;
    auto out = ObjectFactory::create_vector(m.rows(), rd, Structure::VECTOR, "");
    cpu::matrix_vector_multiply(m, v, *out);
    return out;
}
}  // namespace

// A complex128 closure L (C +- C^T) with zero cells (the Pauli-Jordan operator) times x: L times
// the real unit closure's bit matvec of x, the real and imaginary parts of x a pass each.
// The closure is never materialized (16 n^2 / 2 bytes). Null: not this case.
static std::unique_ptr<VectorBase> complex_closure_matvec(const MatrixBase& m, const VectorBase& v) {
    using Z = std::complex<double>;
    const BitClosureMatrix* cc = cls::lazy_closure(m);
    if (!cc || m.get_data_type() != DataType::COMPLEX_FLOAT64 || m.is_subview()) return nullptr;
    const BitView::Cells cells = cc->cells();  // complex128: exact
    if (cells.zero != Z(0.0, 0.0)) return nullptr;
    const Z L = view_value(cells.one, cc->get_scalar(), cc->is_conjugated());  // the logical upper cell
    if (!std::isfinite(L.real()) || !std::isfinite(L.imag())) return nullptr;
    const uint64_t n = m.rows();
    std::vector<Z> x(n);
    if (n) read_rows(*as_row_matrix(v), 0, 1, x.data());
    BitClosure<double> unit(cc->bits(), cc->sign(), 1.0, 0.0);
    auto pass = [&](auto part) {
        auto xv = std::make_unique<DenseVector<double>>(n, std::string());
        double* p = xv->data();
        for (uint64_t i = 0; i < n; ++i) p[i] = part(x[i]);
        auto y = matrix_vector_multiply(unit, *xv);  // the bit kernel (bit_unit 1)
        return std::vector<double>(static_cast<DenseVector<double>&>(*y).data(), static_cast<DenseVector<double>&>(*y).data() + n);
    };
    const auto yr = pass([](Z z) { return z.real(); });
    bool imag = false;
    for (const Z& z : x) imag |= z.imag() != 0.0;
    const auto yi = imag ? pass([](Z z) { return z.imag(); }) : std::vector<double>();
    auto out = std::make_unique<DenseVector<Z>>(n, std::string());
    Z* o = out->data();
    for (uint64_t i = 0; i < n; ++i) o[i] = scalar::multiply(L, Z(yr[i], imag ? yi[i] : 0.0));
    debug_trace::set_last("cpu.matvec.complex_closure");
    return out;
}

// Whether a float64 view of a causal matrix's bits has float32 values only (its cells times its
// factor): rounded to float32 first, as a float64 operand of a float32 product is
// (single_operand), it is then the same view.
static bool bit_view_single_exact(const MatrixBase& m) {
    const double f = m.get_scalar().real();
    auto exact = [f](double x) { return static_cast<double>(static_cast<float>(x * f)) == x * f; };
    const BitView* b = cls::bit_view(m);
    if (b == nullptr || m.get_data_type() != DataType::FLOAT64) return false;
    const BitView::Cells c = b->cells();
    return exact(c.one.real()) && exact(c.zero.real()) && (!c.diag || exact(c.diag->real()));
}

// A causal matrix or a real view of its bits (k C, C +- C^T, transposed or not) times a
// float32, complex64 or complex128 vector (finite): its products with the vector's real and
// imaginary parts in float64, each one pass of the float64 bit kernels, joined and rounded once
// to the result dtype (as the complex64 and half-precision results are; integer cells are exact
// in float64). Those dtypes have no bit kernel of their own: reading C's rows as complex values
// is 20-40x the float64 product, and float32 or complex64 with a view would write the view out
// as an n x n matrix. left: v @ M. Null: not this case.
static std::unique_ptr<VectorBase> bit_split_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const DataType md = m.get_data_type(), vd = v.get_data_type();
    if (md == DataType::FLOAT64 && vd != DataType::COMPLEX_FLOAT64 && !bit_view_single_exact(m)) return nullptr;
    if (is_complex_dtype(md) || m.is_subview() || m.rows() == 0 || m.cols() == 0) return nullptr;
    const BitView* bv = cls::bit_view(m);
    const bool causal = m.get_data_type() == DataType::BIT && m.get_structure() == Structure::TRIANGULAR;
    // (The range asked last: of other storage it is a scan, `(H * 2) @ v` of a float16 file read
    // twice, catalog 584.)
    if (!(causal || (bv && !bv->is_materialized())) || view_leaves_range(m)) return nullptr;
    const std::complex<double> f = m.get_scalar();
    if (f.imag() != 0.0 || !std::isfinite(f.real())) return nullptr;
    const DataType rd = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, vd).result_dtype;
    if (rd != DataType::FLOAT32 && rd != DataType::COMPLEX_FLOAT32 && rd != DataType::COMPLEX_FLOAT64) return nullptr;
    if (vd != DataType::FLOAT32 && vd != DataType::COMPLEX_FLOAT32 && vd != DataType::COMPLEX_FLOAT64) return nullptr;
    const bool cplx = is_complex_dtype(vd);
    if (!cplx && causal) return nullptr;  // the bit kernel takes float32
    const uint64_t n = v.size();
    DenseVector<double> re(n, std::string()), im(cplx ? n : 0, std::string());
    bool imag = false;
    for (uint64_t i = 0; i < n; ++i) {
        const std::complex<double> z = v.get_element_as_complex(i);  // the vector's view value
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return nullptr;  // NumPy's 0 * inf terms
        re.data()[i] = z.real();
        if (cplx) im.data()[i] = z.imag();
        imag |= z.imag() != 0.0;
    }
    auto pass = [&](const DenseVector<double>& x) {
        auto y = left ? vector_matrix_multiply(x, m) : matrix_vector_multiply(m, x);
        return y->get_data_type() == DataType::FLOAT64 ? std::move(y) : nullptr;
    };
    auto yr = pass(re);
    if (!yr) return nullptr;
    std::unique_ptr<VectorBase> yi;
    if (imag && !(yi = pass(im))) return nullptr;
    const uint64_t len = yr->size();
    std::unique_ptr<MatrixBase> row;
    if (cplx) {
        auto w = std::make_unique<DenseMatrix<std::complex<double>>>(1, len, std::string());
        for (uint64_t i = 0; i < len; ++i)
            w->data()[i] = std::complex<double>(yr->get_element_as_double(i), yi ? yi->get_element_as_double(i) : 0.0);
        row = std::move(w);
    } else {
        row = as_row_matrix(*yr);
    }
    auto out = as_vector(rd == row->get_data_type() ? std::move(row) : convert(*row, rd), left && v.is_transposed());
    debug_trace::set_last(left ? "vecmat.bit_split" : "matvec.bit_split");
    return out;
}

// An integer closure C +- C^T (0 off C's bits, an exact integer factor) times an integer or bool
// vector: k (C v +- C^T v) over C's bits (the bit kernels; popcounts for a bool v), exact in int64,
// then the product rule's dtype (not the general integer product, which writes the closure out as
// an n x n float64 matrix for a dgemm). v @ (C +- C^T) comes here too (vecmat).
static std::unique_ptr<VectorBase> closure_int_matvec(const MatrixBase& m, const VectorBase& v) {
    const BitClosureMatrix* cl = cls::lazy_closure(m);
    if (!cl || m.is_subview() || m.rows() == 0) return nullptr;
    const DataType dm = m.get_data_type(), dv = v.get_data_type();
    if (!is_int_dtype(dm) || !(is_int_dtype(dv) || dv == DataType::BIT)) return nullptr;
    const std::optional<double> unit = cl->bit_unit();  // the set cells' value (cells 0 elsewhere)
    if (!unit || std::trunc(*unit) != *unit || std::abs(*unit) > 2147483647.0) return nullptr;
    const DataType r = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, dm, dv).result_dtype;
    if (!is_int_dtype(r)) return nullptr;
    const auto ra = int_range(m), rb = int_range(v);
    if (!ra || !rb) return nullptr;
    if (!bounded_int_dtype(range_scale(range_mul(*ra, *rb), m.cols()), DataType::INT64)) return nullptr;
    const DataType target = product_int_dtype(*ra, *rb, m.cols(), r);
    const uint64_t n = m.rows();
    auto up = std::make_unique<DenseVector<int64_t>>(n, std::string());
    auto down = std::make_unique<DenseVector<int64_t>>(n, std::string());
    cpu::matrix_vector_multiply(cl->bits(), v, *up);
    cpu::matrix_vector_multiply(*cl->bits().transposed_clone(), v, *down);
    const int64_t k = static_cast<int64_t>(*unit), sg = cl->sign();
    int64_t* y = up->data();
    const int64_t* z = down->data();
    for (uint64_t i = 0; i < n; ++i) y[i] = k * (y[i] + sg * z[i]);  // within the bound: no overflow
    debug_trace::set_last("cpu.matvec.int_closure");
    if (target == DataType::INT64) return up;
    return as_vector(convert(*as_row_matrix(*up), target), false);
}

// Structure rule: a dense float / complex matrix (any transpose, conjugation, factor, window)
// times a vector of its dtype is one ?gemv a panel of stored rows with the view in its arguments
// (the panel product; the general product with an n x 1 right-hand side is a gemm, and wrote a
// conjugated view or a window out first: 500).
static std::unique_ptr<VectorBase> dense_gemv_rule(const MatrixBase& m, const VectorBase& v) {
    const DataType dt = m.get_data_type();
    if (!lazy_float(dt) || v.get_data_type() != dt || m.get_structure() != Structure::DENSE ||
        (is_complex_dtype(dt) && v.is_conjugated()) || m.rows() == 0 || m.cols() == 0) {
        return nullptr;
    }
    // A non-finite factor (M * inf, M * nan, x * inf) is no BLAS alpha: inf * (A x) is inf where
    // NumPy's product of the logical values is nan (an element 0: 0 * inf). Composed as complex
    // numbers, (inf + 0i) * (1 + 0i) = inf + nan i, it would be refused besides ("complex factor on
    // real storage"). Such an operand is written out first.
    auto finite = [](std::complex<double> s) { return std::isfinite(s.real()) && std::isfinite(s.imag()); };
    if (!finite(m.get_scalar()) || !finite(v.get_scalar())) {
        const std::unique_ptr<MatrixBase> mw = finite(m.get_scalar()) ? nullptr : write_out(m);
        const std::unique_ptr<VectorBase> vw = finite(v.get_scalar()) ? nullptr : as_vector(write_out(*as_row_matrix(v)), false);
        return dense_gemv_rule(mw ? *mw : m, vw ? *vw : v);
    }
    if (composed_factor_leaves_range(m.get_scalar(), v.get_scalar())) {
        const auto mw = write_out(m);
        return dense_gemv_rule(*mw, *as_vector(write_out(*as_row_matrix(v)), false));
    }
    // A half / single view's values are rounded products: not the factor as alpha (1e300 * A of
    // float32 is +-inf, not 1e300 times the sums). A float64 / complex128 view whose factor takes
    // its values out of range likewise.
    // A factor whose range test would scan the storage: the magnitudes measured on the product's
    // own read and the product kept only if the range holds (501: one pass, not two).
    // A view whose values are rounded products is read by panels of its values (view_rows: the
    // written-out view's product, nothing written; catalog 577).
    if (view_rounds_values(m) && !m.is_subview() && v.get_scalar() == std::complex<double>(1.0, 0.0) && !v.is_conjugated())
        if (const auto src = view_rows(m)) {
            auto out = ObjectFactory::create_vector(m.rows(), dt, Structure::VECTOR);
            if (cpu::rows_gemv(*src, m.base_rows(), m.base_cols(), m.is_transposed(), v, *out)) return out;
        }
    const bool unknown = view_range_unknown(m);
    if (view_rounds_values(m) || (!unknown && view_leaves_range(m))) return dense_gemv_rule(*write_out(m), v);
    if (const auto rv = as_row_matrix(v); view_rounds_values(*rv))
        return dense_gemv_rule(m, *as_vector(write_out(*rv), false));
    std::unique_ptr<VectorBase> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::is_blas_v<T>) {
            out = std::make_unique<DenseVector<T>>(m.rows(), std::string());
        }
    });
    StoredMagnitudes seen;
    const uint64_t version = unknown ? m.shared_mapper()->version() : 0;
    if (!out || !cpu::dense_gemv(m, v, *out, unknown ? &seen : nullptr)) return nullptr;
    if (unknown) {
        remember_magnitudes(m, version, seen);
        if (view_leaves_range(m, seen)) return dense_gemv_rule(*write_out(m), v);
    }
    return out;
}

// Integer matrix-vector products whose sums may pass 2^53 (every case int_matvec_rule's float64
// route does not take), and bits times integers whose sums may pass int64: exact, over the
// stored rows read a block at a time as int64 (the view's values), each row's sum in 128 bits with
// every product and partial sum checked; then each sum checked against the dtype the product rule
// picks (OverflowError past it, as the general product). The general product would write the
// matrix out as a dense integer matrix first (`(C + I) @ x` with int64 values near 2^40 takes
// 200 MB at n = 5,000); this route needs O(n) memory besides a block of rows.
static std::unique_ptr<VectorBase> int_matvec_exact(const MatrixBase& m, const VectorBase& v, DataType r) {
    if (m.rows() == 0 || m.cols() == 0 || cls::closure(m) ||
        m.get_structure() == Structure::IDENTITY)
        return nullptr;
    const auto ra = int_range(m), rb = int_range(v);
    if (!ra || !rb) return nullptr;
    const DataType target = product_int_dtype(*ra, *rb, m.cols(), r);
    if (!is_int_dtype(target)) return nullptr;
    const uint64_t rows = m.rows(), cols = m.cols();
    std::vector<int64_t> x(cols);
    read_rows(*as_row_matrix(v), 0, 1, x.data());
    // uint64 elements are read as their bits in int64: taken back as unsigned.
    const bool ux = v.get_data_type() == DataType::UINT64, um = m.get_data_type() == DataType::UINT64;
    std::vector<int128> y(rows);
    std::atomic<bool> overflow{false};
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 15) / cols);
    const uint64_t blocks = (rows + block - 1) / block;
    ParallelFor(0, blocks, [&](size_t b) {
        if (overflow.load(std::memory_order_relaxed)) return;
        const uint64_t i0 = b * block, i1 = std::min(rows, i0 + block);
        const core::PoolScratch<int64_t> buf((i1 - i0) * cols);
        read_rows(m, i0, i1, buf.get());
        for (uint64_t i = i0; i < i1; ++i) {
            const int64_t* row = buf.get() + (i - i0) * cols;
            int128 acc{0}, p;
            for (uint64_t j = 0; j < cols; ++j) {
                if (row[j] == 0) continue;  // (bits and triangles: most of a row)
                const int128 a = um ? int128{static_cast<uint64_t>(row[j])} : int128{row[j]};
                const int128 c = ux ? int128{static_cast<uint64_t>(x[j])} : int128{x[j]};
                if (mul_overflow(a, c, &p) || add_overflow(acc, p, &acc)) {
                    overflow = true;
                    return;
                }
            }
            y[i] = acc;
        }
    });
    if (overflow) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    for (const int128& value : y)
        if (bounded_int_dtype(IntRange{value, value}, target) != target)
            throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    auto out = ObjectFactory::create_vector(rows, target, Structure::VECTOR, "");
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_int) {
            T* o = static_cast<DenseVector<T>&>(*out).data();
            for (uint64_t i = 0; i < rows; ++i) o[i] = static_cast<T>(y[i]);
        }
    });
    debug_trace::set_last("cpu.matvec.int_exact");
    return out;
}

// y_i = d_i x_i stored as T, every product known to fit T (the caller's bound).
template <typename T>
static bool store_diagonal_products(const int128* d, const int64_t* x, bool ux, uint64_t n, T* o) {
    for (uint64_t i = 0; i < n; ++i) {
        const int128 c = ux ? int128{static_cast<uint64_t>(x[i])} : int128{x[i]};
        o[i] = static_cast<T>(d[i] * c);
    }
    return true;
}

// An integer or bool diagonal times an integer vector: y_i = d_i x_i, exact, n products in the
// dtype the product rule picks (x @ D comes here as D^T @ x), not all n^2 elements through
// the row reader (the axis sums of `D != 0`, so `any(axis)`).
// Null: not a plain DiagonalMatrix of an integer or bool dtype.
static std::unique_ptr<VectorBase> int_diagonal_matvec(const MatrixBase& m, const VectorBase& v, DataType target) {
    const uint64_t n = m.rows();
    std::vector<int128> d(n);
    if (m.get_structure() != Structure::DIAGONAL || !is_integer_or_bit(m.get_data_type())) return nullptr;
    visit_dtype(m.get_data_type(), [&](auto tag) {  // the stored diagonal as exact integers
        using T = typename decltype(tag)::type;
        using R = rules::Rules<T>;
        if constexpr (R::is_int || R::is_bool) {
            const T* s = cls::expect<DiagonalMatrix<T>>(m).data();
            for (uint64_t i = 0; i < n; ++i) {
                if constexpr (R::kind != rules::Kind::Signed) d[i] = int128{static_cast<uint64_t>(s[i])};
                else d[i] = int128{static_cast<int64_t>(s[i])};
            }
        }
    });
    std::vector<int64_t> x(n);
    read_rows(*as_row_matrix(v), 0, 1, x.data());
    const bool ux = v.get_data_type() == DataType::UINT64;
    auto out = ObjectFactory::create_vector(n, target, Structure::VECTOR, "");
    // The products' bound from d's and x's ranges: inside the target, each product is stored
    // without its own range check (per element it cost 29 ms at n = 10^6, NumPy's d * x 0.3).
    if (n > 0) {
        IntRange rd{d[0], d[0]}, rx;
        rx.lo = rx.hi = ux ? int128{static_cast<uint64_t>(x[0])} : int128{x[0]};
        for (uint64_t i = 0; i < n; ++i) {
            const int128 c = ux ? int128{static_cast<uint64_t>(x[i])} : int128{x[i]};
            if (d[i] < rd.lo) rd.lo = d[i];
            if (rd.hi < d[i]) rd.hi = d[i];
            if (c < rx.lo) rx.lo = c;
            if (rx.hi < c) rx.hi = c;
        }
        if (bounded_int_dtype(range_mul(rd, rx), target) == target) {
            bool stored = false;
            visit_dtype(target, [&](auto tag) {
                using T = typename decltype(tag)::type;
                if constexpr (rules::Rules<T>::is_int) {
                    stored = store_diagonal_products(d.data(), x.data(), ux, n, static_cast<DenseVector<T>&>(*out).data());
                }
            });
            if (stored) {
                debug_trace::set_last("cpu.matvec.int_diagonal");
                return out;
            }
        }
    }
    std::vector<int128> y(n);
    for (uint64_t i = 0; i < n; ++i) {
        const int128 c = ux ? int128{static_cast<uint64_t>(x[i])} : int128{x[i]};
        if (mul_overflow(d[i], c, &y[i]) || bounded_int_dtype(IntRange{y[i], y[i]}, target) != target)
            throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    }
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_int) {
            T* o = static_cast<DenseVector<T>&>(*out).data();
            for (uint64_t i = 0; i < n; ++i) o[i] = static_cast<T>(y[i]);
        }
    });
    debug_trace::set_last("cpu.matvec.int_diagonal");
    return out;
}

// Integer matrix-vector products (not bit x bit: the bit rules), exactly in float64 when every
// partial sum is below 2^53 in magnitude (the bound: inner dimension x the corner products, the
// same one that chooses the dtype): the blocked row reader and ?gemv, then the n results in the
// dtype the product rule picks (product_int_dtype); the general product would widen the whole
// matrix first. Null: not this case (the general product's exact kernels decide).
static std::unique_ptr<VectorBase> int_matvec_rule(const MatrixBase& m, const VectorBase& v) {
    const DataType dm = m.get_data_type(), dv = v.get_data_type();
    auto int_like = [](DataType d) { return is_int_dtype(d) || d == DataType::BIT; };
    if (!int_like(dm) || !int_like(dv) || (dm == DataType::BIT && dv == DataType::BIT)) return nullptr;
    if (m.rows() == 0 || m.cols() == 0 || cls::closure(m) ||
        m.get_structure() == Structure::IDENTITY)  // (the product's identity rule: a scaling)
        return nullptr;
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, dm, dv).result_dtype;
    if (!is_int_dtype(r)) return nullptr;
    const auto rb = int_range(v);
    if (!rb) return nullptr;
    // A matrix whose extremes would take a scan (a file read twice, catalog 557): the float64
    // product first, the extremes measured on its row read (dense rows, or a packed kind's stored rows: 587); exact if the bound they give is below
    // 2^53 (the common case), else the exact kernel (a second pass, only for huge values).
    auto float_product = [&] {
        auto w = std::make_unique<DenseVector<double>>(m.rows(), std::string());
        cpu::matrix_vector_multiply(m, v, *w);
        return w;
    };
    auto wide = measured({&m}, float_product, /*packed=*/true);
    const auto ra = int_range(m);
    if (!ra) return nullptr;
    if (m.get_structure() == Structure::DIAGONAL && !m.is_subview() && m.rows() == m.cols() &&
        m.get_scalar() == std::complex<double>(1.0, 0.0))
        if (auto out = int_diagonal_matvec(m, v, product_int_dtype(*ra, *rb, m.cols(), r))) return out;
    const IntRange bound = range_scale(range_mul(*ra, *rb), m.cols());
    const int128 lim = int128{1} << 53;
    if (bound.lo < -lim || bound.hi > lim) return int_matvec_exact(m, v, r);
    const DataType target = product_int_dtype(*ra, *rb, m.cols(), r);
    if (!wide) wide = float_product();
    auto out = as_vector(convert(*as_row_matrix(*wide), target), false);  // exact: integers below 2^53
    debug_trace::set_last("cpu.matvec.int_via_f64");
    return out;
}

namespace {

// M @ v (left: v @ M) with a real vector holding inf or nan, M real and not a plain dense float
// matrix: the product of the vector with those entries 0 (every kernel agrees on finite input),
// then each such entry's terms a(i, j) x_j added where (i, j) is not a structural zero. NumPy's
// value (a stored 0 or False times inf is nan) with the structural rule, on every route: the bit
// kernels add the set bits' x_j only (a causal matrix's False bits are stored zeros too), dense
// bool times float16 would skip its False entries, and a diagonal's off-diagonal would give nan
// in some. Exact: a non-finite term absorbs the
// order of the sum. Null: not this case.
std::unique_ptr<VectorBase> nonfinite_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const DataType vd = v.get_data_type(), md = m.get_data_type();
    if (!is_real_float_dtype(vd) || is_complex_dtype(md) || m.is_subview() || v.size() == 0 ||
        m.rows() == 0 || m.cols() == 0)
        return nullptr;
    if (m.get_structure() == Structure::DENSE && is_real_float_dtype(md) &&
        m.get_scalar() == std::complex<double>(1.0, 0.0) && v.get_scalar() == std::complex<double>(1.0, 0.0))
        return nullptr;  // BLAS: NumPy's values already (a factor of either is applied after it: 0 * A @ inf would be 0)
    const uint64_t n = v.size();
    std::vector<double> x(n);
    read_rows(*as_row_matrix(v), 0, 1, x.data());
    std::vector<uint64_t> bad;
    for (uint64_t k = 0; k < n; ++k)
        if (!std::isfinite(x[k])) bad.push_back(k);
    if (bad.empty()) return nullptr;
    std::vector<double> xs = x;
    for (uint64_t k : bad) xs[k] = 0.0;
    auto row = std::make_unique<DenseMatrix<double>>(1, n, std::string());
    std::copy(xs.begin(), xs.end(), row->data());
    // A float16 vector's finite part in float32, as NumPy's half products accumulate: in
    // float16 a finite term past its range is already -inf, and the vector's inf added to it
    // gives nan ([[1, 2]] uint8 @ [inf, -60000] float16: NumPy inf).
    const DataType want = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, vd).result_dtype;
    // (Only for a float16 result: with a wider matrix the vector's own dtype keeps the product's,
    // float64 with float64; in float32 it gives float32.)
    const auto v0 = as_vector(convert(*row, vd == DataType::FLOAT16 && want == DataType::FLOAT16 ? DataType::FLOAT32 : vd),
                              v.is_transposed());
    // The matrix's own non-finite values are 0 in the product too, and their terms added below:
    // a stored inf times the vector's zeroed entry is nan (diag([inf, 1]) @ [inf, 1] must not
    // give [nan, 1]; (2 * M) @ v of a dense M too).
    const StructuralRule rule(m);
    std::vector<NonfiniteEntry> bad_m;
    if (!nonfinite_entries(m, rule, bad_m)) bad_m.clear();
    std::unique_ptr<MatrixBase> m0;
    if (!bad_m.empty()) {
        m0 = convert(m, md, Keep::Structure);  // its values, factor 1
        for (const NonfiniteEntry& e : bad_m) m0->set_element_as_double(e.i, e.j, 0.0);
    }
    const MatrixBase& mz = m0 ? *m0 : m;
    std::unique_ptr<VectorBase> out = left ? vector_matrix_multiply(*v0, mz) : matrix_vector_multiply(mz, *v0);
    const DataType rd = out->get_data_type();
    if (!is_real_float_dtype(rd)) return out;
    // Plain storage to patch (a result can be a view: v @ (-2 I) is -2 times the stored values).
    if (out->get_structure() != Structure::VECTOR ||  // (a real float dtype: DenseVector<double / float / half>)
        out->get_scalar() != std::complex<double>(1.0, 0.0) || out->is_conjugated()) {
        const bool t = out->is_transposed();
        out = as_vector(write_out(*as_row_matrix(*out)), t);
    }
    const uint64_t len = out->size();
    std::vector<double> extra(len, 0.0);
    std::vector<char> hit(len, 0);
    for (uint64_t k : bad) {
        for (uint64_t r = 0; r < len; ++r) {
            const uint64_t i = left ? k : r, j = left ? r : k;
            if (rule.at(i, j)) continue;
            extra[r] += m.get_element_as_double(i, j) * x[k];
            hit[r] = 1;
        }
    }
    // The matrix's non-finite terms against a finite entry (the others are counted above).
    for (const NonfiniteEntry& e : bad_m) {
        const uint64_t k = left ? e.i : e.j, r = left ? e.j : e.i;
        if (!std::isfinite(x[k])) continue;
        extra[r] += e.v * x[k];
        hit[r] = 1;
    }
    visit_dtype(out->get_data_type(), [&](auto tag) {  // (plain storage of a real float dtype, above)
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_real) add_nonfinite_terms(cls::expect<DenseVector<T>>(*out), extra, hit);
    });
    if (want == DataType::FLOAT16 && out->get_data_type() != want) {
        const bool t = out->is_transposed();
        out = as_vector(convert(*as_row_matrix(*out), want), t);
    }
    debug_trace::set_last(left ? "vecmat.nonfinite" : "matvec.nonfinite");
    return out;
}

// A real structured matrix times a complex vector holding inf or nan (a complex128 result): two
// real products, A re(x) + i A im(x), each through this entry, whose non-finite rule keeps a
// structural zero 0 against inf. Through the complex row reader every structural zero would be
// 0 + 0j and 0 * inf would make every row nan (Differences from NumPy: products skip structural zeros). Null:
// not this case (finite vectors keep the one complex product).
static std::unique_ptr<VectorBase> real_complex_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const DataType md = m.get_data_type(), vd = v.get_data_type();
    const Structure st = m.get_structure();
    const DataType rd = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, vd).result_dtype;
    if ((vd != DataType::COMPLEX_FLOAT64 && vd != DataType::COMPLEX_FLOAT32) || is_complex_dtype(md) ||
        m.get_scalar().imag() != 0.0 || st == Structure::DENSE || st == Structure::IDENTITY ||
        cls::closure(m) != nullptr || v.size() == 0 || m.rows() == 0 || m.cols() == 0 ||
        (rd != DataType::COMPLEX_FLOAT64 && rd != DataType::COMPLEX_FLOAT32))
        return nullptr;
    const uint64_t n = v.size();
    std::vector<std::complex<double>> x(n);
    read_rows(*as_row_matrix(v), 0, 1, x.data());
    if (std::all_of(x.begin(), x.end(), [](const std::complex<double>& z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }))
        return nullptr;
    // The parts in the vector's real precision (complex64: float32, exact), so each real product
    // follows the dtype rules a real vector of that precision does.
    auto part = [&](bool imag) -> std::unique_ptr<VectorBase> {
        auto row = std::make_unique<DenseMatrix<double>>(1, n, std::string());
        for (uint64_t k = 0; k < n; ++k) row->data()[k] = imag ? x[k].imag() : x[k].real();
        if (vd == DataType::COMPLEX_FLOAT32) return as_vector(convert(*row, DataType::FLOAT32), false);
        return as_vector(std::move(row), false);
    };
    const auto xr = part(false), xi = part(true);
    const auto yr = left ? vector_matrix_multiply(*xr, m) : matrix_vector_multiply(m, *xr);
    const auto yi = left ? vector_matrix_multiply(*xi, m) : matrix_vector_multiply(m, *xi);
    const uint64_t ny = yr->size();
    std::vector<double> pr(ny), pi(ny);
    read_rows(*as_row_matrix(*yr), 0, 1, pr.data());
    read_rows(*as_row_matrix(*yi), 0, 1, pi.data());
    std::unique_ptr<VectorBase> out;
    if (rd == DataType::COMPLEX_FLOAT64) {
        auto o = std::make_unique<DenseVector<std::complex<double>>>(ny, std::string());
        for (uint64_t k = 0; k < ny; ++k) o->data()[k] = std::complex<double>(pr[k], pi[k]);
        out = std::move(o);
    } else {  // complex64: float32 parts (the rules gave a float32 product), exact in float
        auto o = std::make_unique<DenseVector<std::complex<float>>>(ny, std::string());
        for (uint64_t k = 0; k < ny; ++k) o->data()[k] = std::complex<float>(static_cast<float>(pr[k]), static_cast<float>(pi[k]));
        out = std::move(o);
    }
    out->set_transposed(left && v.is_transposed());
    debug_trace::set_last("matvec.real_times_complex");
    return out;
}
}  // namespace

namespace {
// A scaled rectangular identity times a vector: the plain identity times the scaled vector (as
// dispatch_matmul). Null: not this case.
std::unique_ptr<VectorBase> rect_identity_product(const MatrixBase& m, const VectorBase& v, bool left);

// float32 with float64 (or complex64 with a 64-bit operand) in a matrix-vector product: the
// double operand rounded first (single_operand; a dense matrix is rounded as its rows are read).
// Null: nothing to round.
std::unique_ptr<VectorBase> single_precision_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const DataType dm = m.get_data_type(), dv = v.get_data_type();
    auto single = [](DataType d) { return d == DataType::FLOAT32 || d == DataType::COMPLEX_FLOAT32; };
    auto dbl = [](DataType d) { return d == DataType::FLOAT64 || d == DataType::COMPLEX_FLOAT64; };
    if (!((single(dm) && dbl(dv)) || (dbl(dm) && single(dv)))) return nullptr;
    const DataType r = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, dm, dv).result_dtype;
    // (A dense matrix is read in single precision a block of rows at a time by the matrix-vector
    // kernel, its values rounded there: not written out whole first.)
    const auto wm = m.get_structure() == Structure::DENSE ? nullptr : single_operand(m, r);
    auto wrow = single_operand(*as_row_matrix(v), r);
    if (!wm && !wrow) return nullptr;
    const auto wv = wrow ? as_vector(std::move(wrow), v.is_transposed()) : nullptr;
    const MatrixBase& mm = wm ? *wm : m;
    const VectorBase& vv = wv ? *wv : v;
    return left ? vector_matrix_multiply(vv, mm) : matrix_vector_multiply(mm, vv);
}
}  // namespace

namespace {
// The plan of a matrix-vector product (core/MemoryPlan.hpp). The RAM route has the matrix's
// file in memory beside its result (its working memory: the file's bytes; nothing for storage
// already in RAM); past the room, the out-of-core route reads the file once by panels of stored
// rows (the panel product, ooc/Panels.hpp: one panel of working memory, a single front-to-back
// scan). Both declare twice the operands' storage and the result plus 64 MB as temporaries: a
// copy of the matrix (an int8 matrix widened for a float vector) runs while it fits in the room;
// a temporary that would spill to disk (the bits of C written out as int64: 320 GB at
// n = 200,000) is refused. The plan decides whether a call runs and names its route; the panels
// are the same on both routes, so it never decides what the call computes.
core::Cost matvec_cost(const MatrixBase& m, const VectorBase& v, bool left) {
    uint64_t ms = m.rows() * m.cols() * 16;  // (no storage of its own read here: the widest element)
    uint64_t file = 0;
    if (const auto mp = m.shared_mapper(); mp && !mp->is_pending()) {
        ms = mp->get_data_size();
        if (m.is_file_backed()) file = ms;
    }
    const uint64_t vs = (v.size() + m.rows() + m.cols()) * 16;
    const uint64_t temps = 2 * (ms + vs) + (uint64_t{64} << 20);
    core::Cost c;
    c.op = left ? "vector @ matrix" : "matrix @ vector";
    c.result_bytes = (left ? m.cols() : m.rows()) * 16;
    c.routes[0] = core::Route{"ram.matvec", file, file, temps, 1.0, false};
    c.n_routes = 1;
    if (file) {
        const uint64_t panel = std::min<uint64_t>(file, ooc::kPanelBytes);
        c.routes[1] = core::Route{"ooc.panel_product", 0, 2 * panel, temps, 1.0, true};
        c.n_routes = 2;
    }
    return c;
}

// A scaled bit matrix (k C, k an exact integer) times an integer or bool vector: k (C x), C x
// over the bits (exact), then the factor (checked). Where k C x's bound passes 2^53 the general
// integer product would write k C out as a dense integer matrix: (2 C) @ x with int64 values
// near 2^40 takes 818 MB at n = 5,000 for a 40 KB result, and at n = 200,000 it exhausts the
// machine's memory and disk.
// An integer cast view k * C (int8 / int16 / int32), or nullptr.
static const BitView* int_cast_view(const MatrixBase& m) {
    const BitView* b = cls::bit_view(m);
    return b && m.get_structure() == Structure::TRIANGULAR && is_int_dtype(m.get_data_type()) ? b : nullptr;
}
static std::optional<int64_t> scaled_bit_unit(const MatrixBase& m) {
    const BitView* b = int_cast_view(m);
    if (!b || b->is_materialized()) return std::nullopt;
    const BitView::Cells c = b->cells();
    if (c.zero != 0.0 || c.diag) return std::nullopt;
    const std::complex<double> f = m.get_scalar();
    if (!scalar::is_exact_int_factor(f)) return std::nullopt;
    const double k = c.one.real() * f.real();
    if (std::abs(k) > 9.0e15) return std::nullopt;
    return static_cast<int64_t>(k);
}
std::unique_ptr<VectorBase> scaled_bit_int_matvec(const MatrixBase& m, const VectorBase& v) {
    const DataType dv = v.get_data_type();
    if (!(is_int_dtype(dv) || dv == DataType::BIT) || m.is_conjugated() || m.is_subview()) return nullptr;
    const std::optional<int64_t> k = scaled_bit_unit(m);
    if (!k) return nullptr;
    const TriangularMatrix<bool>& bits = *cls::view_bits(m);
    const auto bt = m.is_transposed() ? bits.transpose() : nullptr;
    const auto y = matrix_vector_multiply(bt ? *bt : static_cast<const MatrixBase&>(bits), v);
    if (!is_int_dtype(y->get_data_type())) return nullptr;
    auto out = as_vector(scalar_op(*as_row_matrix(*y), ScalarOpKind::Mul, ScalarArg::from_int64(*k)), false);
    // The dtype of the product of k C's dtype with the vector's, as the dense route gives
    // (product_int_dtype; exact: the bound holds every value), not C x's dtype times k, which
    // would make (2 C) @ uint8 v uint8 (NumPy and the dense copy: int16) and @ bool v int32 (int8).
    // A signed matrix with a uint64 vector: the uint64 rule (int64 when it holds both operands and
    // the bound, else uint64 when the bound is non-negative; the dense copy gives int64).
    const DataType dm = m.get_data_type();
    const auto ra = int_range(m), rb = int_range(v);
    if (ra && rb) {
        DataType t = DataType::UNKNOWN;
        if (uint64_with_signed(dm, dv)) {
            const IntRange bound = range_scale(range_mul(*ra, *rb), m.cols());
            t = uint64_with_signed_dtype(*ra, *rb, bound);
        } else {
            const DataType r = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, dm, dv).result_dtype;
            if (is_int_dtype(r)) t = product_int_dtype(*ra, *rb, m.cols(), r);
        }
        const auto ro = int_range(*as_row_matrix(*out));
        if (is_int_dtype(t) && t != out->get_data_type() && ro && bounded_int_dtype(*ro, t))
            out = as_vector(convert(*as_row_matrix(*out), t), false);
    }
    debug_trace::set_last("cpu.matvec.bit_scaled_int");
    return out;
}
}  // namespace

// A view's factor carried through a matrix-vector product is applied after the stored values'
// sums, which can leave the result dtype's range on their own ((0.25 D) @ v of 3e38 in float32:
// D v is inf, the values' product 2.25e38). The product's result tells (a
// scan of n values, not of the matrix): an inf or nan, or a sum below the normal range before
// the factor, and the product is taken again on the view's values (its class kept).
static thread_local bool g_carried_check = false;
static bool carried_factor(const MatrixBase& m) {
    const std::complex<double> f = m.get_scalar();
    const DataType md = m.get_data_type();
    return !g_carried_check && f != std::complex<double>(1.0, 0.0) && f != std::complex<double>(-1.0, 0.0) &&
           std::isfinite(f.real()) && std::isfinite(f.imag()) && !m.is_subview() &&
           m.get_structure() != Structure::IDENTITY && (is_real_float_dtype(md) || is_complex_dtype(md));
}
static bool carried_result_suspect(const VectorBase& y, std::complex<double> f) {
    const DataType rd = y.get_data_type();
    double low = std::numeric_limits<double>::min();
    if (rd == DataType::FLOAT32 || rd == DataType::COMPLEX_FLOAT32) low = std::numeric_limits<float>::min();
    else if (rd == DataType::FLOAT16 || rd == DataType::COMPLEX_FLOAT16) low = 6.103515625e-05;
    const double tiny = low * std::max(std::abs(f.real()) + std::abs(f.imag()), 1.0);
    auto bad = [tiny](double x) { return !std::isfinite(x) || (x != 0.0 && std::abs(x) < tiny); };
    // (The storage itself: an accessor call per element is the generic path.)
    if (y.get_scalar() != std::complex<double>(1.0, 0.0)) {  // (a view result: its values)
        for (uint64_t i = 0; i < y.size(); ++i) {
            const std::complex<double> z = y.get_element_as_complex(i);
            if (bad(z.real()) || bad(z.imag())) return true;
        }
        return false;
    }
    return visit_dtype(y.get_data_type(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        constexpr bool cplx = std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>> ||
                              std::is_same_v<T, complex_half>;
        constexpr bool real = std::is_same_v<T, double> || std::is_same_v<T, float> || std::is_same_v<T, float16_t>;
        if constexpr (cplx || real) {
            if (y.get_structure() != Structure::VECTOR) return false;
            const T* p = cls::expect<DenseVector<T>>(y).data();
            for (uint64_t i = 0; i < y.size(); ++i) {
                if constexpr (cplx) {
                    if (bad(static_cast<double>(p[i].real())) || bad(static_cast<double>(p[i].imag()))) return true;
                } else {
                    if (bad(static_cast<double>(p[i]))) return true;
                }
            }
        }
        return false;  // (integer results: no factor rounding)
    });
}
static bool carried_vector_factor(const VectorBase& v) {
    const std::complex<double> f = v.get_scalar();
    const DataType vd = v.get_data_type();
    return !g_carried_check && f != std::complex<double>(1.0, 0.0) && f != std::complex<double>(-1.0, 0.0) &&
           std::isfinite(f.real()) && std::isfinite(f.imag()) && (is_real_float_dtype(vd) || is_complex_dtype(vd));
}
// `product(m, v)` with the check above; a suspect result: again on the values of whichever
// operand carries a factor (the vector's too: int32 [[2]] @ (0.5 * [1e308]) is not inf).
template <typename Product>
static std::unique_ptr<VectorBase> with_carried_check(const MatrixBase& m, const VectorBase& v, Product&& product) {
    const bool on_m = carried_factor(m), on_v = carried_vector_factor(v);
    g_carried_check = true;
    std::unique_ptr<VectorBase> y;
    try {
        y = product(m, v);
    } catch (...) {
        g_carried_check = false;
        throw;
    }
    g_carried_check = false;
    const std::complex<double> f = (on_m ? m.get_scalar() : std::complex<double>(1.0, 0.0)) *
                                   (on_v ? v.get_scalar() : std::complex<double>(1.0, 0.0));
    if (!carried_result_suspect(*y, f)) return y;
    std::unique_ptr<MatrixBase> wm;
    std::unique_ptr<VectorBase> wv;
    if (on_m) {
        wm = convert(m, m.get_data_type(), Keep::Structure);
        if (wm->get_scalar() != std::complex<double>(1.0, 0.0)) wm.reset();
    }
    if (on_v) wv = as_vector(convert(*as_row_matrix(v), v.get_data_type()), v.is_transposed());
    if (!wm && !wv) return y;
    return product(wm ? *wm : m, wv ? *wv : v);
}

namespace {
// A pending sum and a vector: (A +- B) x = A x +- B x, x (A +- B) likewise (LAZY.md L3.4), each term
// on its own route (recursively: a relation's from the order layer, a product's as two products,
// a stored matrix's one pass), nothing n x n formed. Float / complex results whose terms give that
// dtype with x (tier A: the terms' rounding, not the sum's; an integer sum is exact by its value
// bounds); null otherwise (the sum is computed).
std::unique_ptr<VectorBase> lazy_sum_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const auto s = pending_sum_view(m);
    if (!s) return nullptr;
    auto mv = [&v](const MatrixBase& x) {
        return promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, x.get_data_type(), v.get_data_type()).result_dtype;
    };
    const DataType r = mv(m);
    if (!lazy_float(r) || mv(*s->left) != r || mv(*s->right) != r) return nullptr;
    std::unique_ptr<VectorBase> sv;
    if (s->factor != std::complex<double>(1.0, 0.0) && !(sv = scaled_vector_view(v, s->factor))) return nullptr;
    const VectorBase& x = sv ? *sv : v;
    auto times = [&](const MatrixBase& t) { return left ? vector_matrix_multiply(x, t) : matrix_vector_multiply(t, x); };
    auto out = binary_op(*times(*s->left), *times(*s->right), s->subtract ? VectorBinaryOp::Sub : VectorBinaryOp::Add);
    if (out->get_data_type() != r) throw std::logic_error("lazy sum product: the terms' products are not the planned dtype");
    if (left) out->set_transposed(v.is_transposed());
    debug_trace::set_last(left ? "lazy.sum.vecmat" : "lazy.sum.matvec");
    return out;
}

// A scaled view of packed float storage whose range test would scan it first ((2 * S) @ v of a
// file read twice, catalog 574): the packed kernel's product with the stored magnitudes measured
// on its own read, kept if the range holds and the carried factor's check passes (the rules
// below, now with the magnitudes kept: no scan). Null otherwise (those rules decide).
std::unique_ptr<VectorBase> measured_packed_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const Structure st = m.get_structure();
    const DataType md = m.get_data_type();
    if ((st != Structure::TRIANGULAR && !is_symmetric_family(st)) || m.is_subview() || !view_range_unknown(m) ||
        factor_not_finite(m) || !lazy_float(md) || m.rows() != m.cols() ||
        promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, v.get_data_type()).result_dtype != md)
        return nullptr;
    const auto t = left ? m.transpose() : nullptr;
    const MatrixBase& op = left ? *t : m;
    auto out = ObjectFactory::create_vector(m.rows(), md, Structure::VECTOR);
    StoredMagnitudes seen;
    const uint64_t version = m.shared_mapper()->version();
    if (!cpu::packed_gemv(op, v, *out, &seen)) return nullptr;
    remember_magnitudes(m, version, seen);
    const std::complex<double> f = (carried_factor(m) ? m.get_scalar() : std::complex<double>(1.0, 0.0)) *
                                   (carried_vector_factor(v) ? v.get_scalar() : std::complex<double>(1.0, 0.0));
    if (view_leaves_range(m, seen) || carried_result_suspect(*out, f)) return nullptr;
    if (left) out->set_transposed(v.is_transposed());
    return out;
}

// A pending element-wise result whose stored rows its operands give (elementwise_rows) and a
// vector of its dtype, no factor on either: the product from those rows made a panel at a time
// (dense: the panel product, the eager result's product bit for bit; packed: the packed kernel),
// each operand read once, nothing n x n written ((A + A) @ v, (S + S) @ v, abs(S) @ v; catalog
// 574). Null otherwise (the terms' products, or the result computed).
std::unique_ptr<VectorBase> rows_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const DataType dt = m.get_data_type();
    // Packed integer rows times a float64 vector: the packed kernel reading them in float64 (as the
    // stored result's product).
    const bool int_rows = is_int_dtype(dt) && m.get_structure() != Structure::DENSE && v.get_data_type() == DataType::FLOAT64 &&
                          m.get_scalar() == std::complex<double>(1.0, 0.0) && v.get_scalar() == std::complex<double>(1.0, 0.0) &&
                          promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, dt, DataType::FLOAT64).result_dtype ==
                              DataType::FLOAT64;
    if ((!lazy_float(dt) || v.get_data_type() != dt || (m.is_conjugated() && is_complex_dtype(dt))) && !int_rows) return nullptr;
    const auto src = elementwise_rows(m);
    if (!src) return nullptr;
    if (int_rows) {
        auto out = ObjectFactory::create_vector(left ? m.cols() : m.rows(), DataType::FLOAT64, Structure::VECTOR);
        cpu::matrix_vector_multiply(left ? *m.transpose() : m, v, *out);
        if (left) out->set_transposed(v.is_transposed());
        return out;
    }
    // A factor: the packed kernel's (its range measured on the same read), as for stored rows.
    if (m.get_scalar() != std::complex<double>(1.0, 0.0))
        return m.get_structure() == Structure::DENSE ? nullptr : measured_packed_product(m, v, left);
    auto out = ObjectFactory::create_vector(left ? m.cols() : m.rows(), dt, Structure::VECTOR);
    const bool done = m.get_structure() == Structure::DENSE
                          ? cpu::rows_gemv(*src, m.base_rows(), m.base_cols(), m.is_transposed() != left, v, *out)
                          : cpu::packed_gemv(left ? *m.transpose() : m, v, *out);
    if (!done) return nullptr;
    if (left) out->set_transposed(v.is_transposed());
    return out;
}

// A pending stepped selection and a vector: S[rows, cols] x read where it is used (A15,
// cpu::selection_gemv: the gathered copy's panels from S's selected stored rows, nothing written).
// A vector of the selection's dtype without factor or conjugation; null otherwise (the selection
// is gathered, then multiplied).
std::unique_ptr<VectorBase> lazy_selection_product(const MatrixBase& m, const VectorBase& v, bool left) {
    const auto s = pending_selection_view(m);
    if (!s || v.get_data_type() != m.get_data_type()) return nullptr;
    auto out = ObjectFactory::create_vector(left ? m.cols() : m.rows(), m.get_data_type(), Structure::VECTOR);
    if (!cpu::selection_gemv(*s->source, s->rows, s->cols, left, v, *out)) return nullptr;
    if (left) out->set_transposed(v.is_transposed());
    return out;
}

// A scaled half-precision view of a triangle, a symmetric-family class or a diagonal (not a
// window) whose product is half precision: its values are rounded products (2 * 40000 is inf in
// float16), made in its own class first, one pass in stored order, and the product taken on that.
// Through the range test and the general rules it was read three or four times (the magnitudes'
// scan, then the view written out dense: a mirrored or transposed packed view 3-16 times through
// the read gate, ACCESS_PLANNER.md §2); a diagonal written out dense at n = 10^5 would ask for
// 20 GB. Its values in its class (M @ v and v @ M), or null.
std::unique_ptr<MatrixBase> half_view_values(const MatrixBase& m, const VectorBase& v) {
    const DataType md = m.get_data_type();
    const Structure st = m.get_structure();
    if ((md != DataType::FLOAT16 && md != DataType::COMPLEX_FLOAT16) || m.is_subview() || !view_rounds_values(m) ||
        (st != Structure::DIAGONAL && st != Structure::TRIANGULAR && !is_symmetric_family(st)) ||
        promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, md, v.get_data_type()).result_dtype != md)
        return nullptr;
    return convert(m, md, Keep::Structure);
}
}  // namespace

// Matrix-vector products, NumPy's matmul with a 1-D operand: one path with matmul. The vector
// is an n x 1 column (M @ v) or a 1 x n row (v @ M) over its own storage (as_row_matrix, its
// view kept), so every structure, dtype, view and matmul rule (identity, bit-packed,
// triangular, diagonal, dense; integer overflow raises) applies. Structure rule: a lazy
// closure C +- C^T over causal bits keeps its two-pass bit kernel (no materialisation) when
// the result is float64.
std::unique_ptr<VectorBase> matrix_vector_multiply(const MatrixBase& m, const VectorBase& v) {
    if (m.cols() != v.size()) throw std::invalid_argument("Matrix columns must match vector size");
    if (block::grid_of(m)) {  // a grid: its product with v as an n x 1 matrix (BlockOps.hpp), gathered
        auto col = as_row_matrix(v);
        col->set_transposed(true);
        const auto p = block::matmul(m, *col);
        return as_vector(convert(*p, p->get_data_type()), false);
    }
    const core::Plan plan(matvec_cost(m, v, false));
    if (auto r = rect_identity_product(m, v, false)) return r;
    // A diagonal: D x is diag(D) * x (one term a row), the vector family's element-wise product,
    // O(n) in one pass, where its dtype is the product's (floats and complex; integers: int_matvec_rule's exact
    // diagonal). Its values through the view (diagonal_of), so no view rule below is needed.
    if (m.get_structure() == Structure::DIAGONAL && !m.is_subview() && m.rows() == m.cols()) {
        const DataType rd = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(),
                                               v.get_data_type()).result_dtype;
        const bool wide = is_blas_dtype(rd);
        if (wide && promotion::resolve(promotion::BinaryOp::ElementwiseMultiply, m.get_data_type(), v.get_data_type())
                            .result_dtype == rd) {
            auto out = binary_op(*diagonal_of(m, 0), v, VectorBinaryOp::Mul);
            debug_trace::set_last("cpu.matvec.diagonal");
            return out;
        }
    }
    if (uint64_with_signed(m.get_data_type(), v.get_data_type())) {  // (dot's comment)
        auto col = as_row_matrix(v);
        col->set_transposed(true);  // n x 1
        return as_vector(dispatch_matmul(m, *col), /*transposed=*/false);
    }
    if (auto r = bit_split_product(m, v, false)) return r;
    if (auto r = real_complex_product(m, v, false)) return r;
    if (auto r = single_precision_product(m, v, false)) return r;
    if (auto r = nonfinite_product(m, v, false)) return r;
    if (auto out = rows_product(m, v, false)) return out;
    if (auto out = lazy_sum_product(m, v, false)) return out;
    if (auto out = lazy_selection_product(m, v, false)) return out;
    // A pending product: (A @ B) x = A (B x), two matrix-vector products and no
    // matrix product (recursively: a chain is k of them). Float / complex results (tier A).
    // A view of one (s * P, P.T): s (L R) x with (L, R) = (A, B) or (B^T, A^T), the factor on x.
    if (const auto p = pending_product_view(m)) {
        auto mv = [](DataType x, DataType y) {
            return promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, x, y).result_dtype;
        };
        const DataType r = (lazy_float(m.get_data_type()) || lazy_float(v.get_data_type()))
                               ? mv(m.get_data_type(), v.get_data_type()) : DataType::UNKNOWN;
        if (lazy_float(r) && mv(p->left->get_data_type(), mv(p->right->get_data_type(), v.get_data_type())) == r) {
            std::unique_ptr<VectorBase> sv;
            if (p->factor != std::complex<double>(1.0, 0.0)) sv = scaled_vector_view(v, p->factor);
            if (sv || p->factor == std::complex<double>(1.0, 0.0)) {
                auto x = matrix_vector_multiply(*p->right, sv ? *sv : v);
                auto out = matrix_vector_multiply(*p->left, *x);
                debug_trace::set_last("lazy.matvec");
                return out;
            }
        }
    }
    if (auto out = measured_packed_product(m, v, false)) return out;
    if (const auto w = half_view_values(m, v)) return matrix_vector_multiply(*w, v);
    // A structured view whose factor takes its values out of range (T * inf: nan at its stored
    // zeros, 0 at the structural ones; row sums would be inf where the values give nan): its values
    // first, class kept (dense views: dense_gemv_rule).
    // An inf / nan factor too, whatever the dtype (the kept magnitudes answer for float64 only:
    // float32 (inf * T) @ v would apply inf after the sum, -inf where the values give nan).
    if (m.get_structure() != Structure::DENSE && !m.is_subview() && (view_leaves_range(m) || factor_not_finite(m))) {
        auto w = convert(m, m.get_data_type(), Keep::Structure);
        if (!factor_not_finite(*w)) return matrix_vector_multiply(*w, v);
    }
    if (carried_factor(m) || carried_vector_factor(v))
        return with_carried_check(m, v, [](const MatrixBase& x, const VectorBase& y) { return matrix_vector_multiply(x, y); });
    if (auto out = dense_gemv_rule(m, v)) return out;
    if (auto out = complex_closure_matvec(m, v)) return out;
    if (auto out = closure_int_matvec(m, v)) return out;
    if (const BitClosureMatrix* cl = cls::lazy_closure(m)) {
        const DataType vt = v.get_data_type();
        const std::optional<double> k = cl->bit_unit();
        const bool real_v = vt != DataType::COMPLEX_FLOAT16 && vt != DataType::COMPLEX_FLOAT32 && vt != DataType::COMPLEX_FLOAT64;
        if (real_v && k && std::abs(*k) < 1073741824.0 &&
            promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(), vt).result_dtype == DataType::FLOAT64) {
            auto out = std::make_unique<DenseVector<double>>(m.rows(), std::string());
            cpu::matrix_vector_multiply(m, v, *out);
            return out;
        }
    }
    // Structure rule: a structured matrix (not dense, not identity: that is a scaling) with a
    // float64 / complex128 result is read a block of rows at a time and multiplied by the
    // vector there (the CPU kernels), without writing the n x n matrix out.
    {
        const Structure st = m.get_structure();
        const DataType rd = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(),
                                               v.get_data_type()).result_dtype;
        if (auto out = bit_matvec_rule(m, v, rd)) return out;
        // float32 / complex64 results: the packed kernel in that type, for the storage it reads (a
        // triangle, the symmetric family, a diagonal of the result dtype; half precision of the
        // same kind and bool symmetric bytes converted as they are read; not a window). Not
        // written out to an n x n dense matrix first, nor read by full rows (catalog 591, 592).
        const DataType md = m.get_data_type();
        const bool single_storage = md == rd || (rd == DataType::FLOAT32 && (md == DataType::FLOAT16 || md == DataType::BIT)) ||
                                    (rd == DataType::COMPLEX_FLOAT32 && md == DataType::COMPLEX_FLOAT16);
        const bool single = (rd == DataType::FLOAT32 || rd == DataType::COMPLEX_FLOAT32) && !m.is_subview() &&
                            single_storage && !cls::bit_view(m) &&
                            (st == Structure::TRIANGULAR || st == Structure::DIAGONAL || is_symmetric_family(st));
        // Dense storage of another dtype than a float / complex result (int8 M @ float64 x: the
        // eigensolvers' products of an integer matrix) likewise: read a block of rows at a time
        // in the result's type, not written out whole in it on every call.
        // (Not yet real storage with a complex result: its rows read as complex were slower than
        // the complex copy's ?gemv; real x complex products are real ?gemv's, still to come.)
        const bool dense_other = st == Structure::DENSE && m.get_data_type() != rd &&
                                 (rd == DataType::FLOAT64 || rd == DataType::FLOAT32 ||
                                  ((rd == DataType::COMPLEX_FLOAT64 || rd == DataType::COMPLEX_FLOAT32) &&
                                   is_complex_dtype(m.get_data_type())));
        if (((st != Structure::DENSE && st != Structure::IDENTITY &&
              (rd == DataType::FLOAT64 || rd == DataType::COMPLEX_FLOAT64 || single)) || dense_other) &&
            m.rows() > 0 && cls::closure(m) == nullptr) {
            std::unique_ptr<VectorBase> out;
            if (rd == DataType::FLOAT64) out = std::make_unique<DenseVector<double>>(m.rows(), std::string());
            else if (rd == DataType::FLOAT32) out = std::make_unique<DenseVector<float>>(m.rows(), std::string());
            else if (rd == DataType::COMPLEX_FLOAT32) out = std::make_unique<DenseVector<std::complex<float>>>(m.rows(), std::string());
            else out = std::make_unique<DenseVector<std::complex<double>>>(m.rows(), std::string());
            cpu::matrix_vector_multiply(m, v, *out);
            return out;
        }
        // Causal bits or a structured integer matrix (C + I) times a complex64 vector (not dense
        // classes: the device takes no dense bool or integer matrix here): the blocked row reader
        // in complex128 (integer values are exact there), the n results rounded once to complex64
        // (as the half-precision results below). The general product would write the matrix out
        // as a dense complex64 matrix, 8 bytes an element (320 GB at n = 200,000).
        if (rd == DataType::COMPLEX_FLOAT32 && m.rows() > 0 && st != Structure::IDENTITY &&
            (m.get_data_type() == DataType::BIT || is_int_dtype(m.get_data_type())) && st != Structure::DENSE &&
            m.get_scalar().imag() == 0.0 && std::isfinite(m.get_scalar().real()) && !view_leaves_range(m) &&
            cls::closure(m) == nullptr) {
            auto wide = std::make_unique<DenseVector<std::complex<double>>>(m.rows(), std::string());
            cpu::matrix_vector_multiply(m, v, *wide);
            auto out = as_vector(convert(*as_row_matrix(*wide), rd), false);
            debug_trace::set_last("cpu.matvec.bit_complex64");
            return out;
        }
        // Half-precision results (float16 / complex32), any structure: the same blocked row
        // reader in float64 / complex128, then the n results rounded once to the half type. The
        // general product would write the matrix out widened first (n x n float32 / complex64),
        // far slower than NumPy's complex64.
        if ((rd == DataType::FLOAT16 || rd == DataType::COMPLEX_FLOAT16) && m.rows() > 0 &&
            st != Structure::IDENTITY &&  // (the product's identity rule: a scaling, O(n))
            cls::closure(m) == nullptr) {
            // A scaled half view's values are rounded products (2 * 40000 is inf in float16): read
            // in float64 they are finite, and (2 M) x would miss the inf / nan NumPy gives. A
            // dense one of the result dtype the half rows' reader reads by its values (rounded
            // there: catalog 584); a packed class or a diagonal was rounded in its own class
            // above (half_view_values); others written out.
            if (view_rounds_values(m) && !(st == Structure::DENSE && !m.is_subview() && m.get_data_type() == rd))
                return matrix_vector_multiply(*write_out(m), v);
            if (const auto rv = as_row_matrix(v); view_rounds_values(*rv) || factor_not_finite(*rv))
                return matrix_vector_multiply(m, *as_vector(write_out(*rv), false));
            // A non-finite factor is no factor of the sum ((M * inf) x is not inf * (M x): -inf
            // where NumPy has inf * 0 = nan): the view's values, its class kept (a
            // structural zero stays 0), as the float64 product does.
            if (factor_not_finite(m)) {
                auto w = convert(m, m.get_data_type(), Keep::Structure);
                return matrix_vector_multiply(factor_not_finite(*w) ? *write_out(m) : *w, v);
            }
            std::unique_ptr<VectorBase> wide;
            if (rd == DataType::FLOAT16) wide = std::make_unique<DenseVector<double>>(m.rows(), std::string());
            else wide = std::make_unique<DenseVector<std::complex<double>>>(m.rows(), std::string());
            cpu::matrix_vector_multiply(m, v, *wide);
            auto out = as_vector(convert(*as_row_matrix(*wide), rd), false);
            debug_trace::set_last("cpu.matvec.rows_half");
            return out;
        }
    }
    if (auto out = scaled_bit_int_matvec(m, v)) return out;
    if (auto out = int_matvec_rule(m, v)) return out;
    auto col = as_row_matrix(v);
    col->set_transposed(true);  // n x 1
    return as_vector(dispatch_matmul(m, *col), /*transposed=*/false);
}

// The block product of the iterative eigensolver (CpuBlockKrylov.cpp): Y = M X for w float64
// vectors (X and Y n x w, row-major), column c matrix_vector_multiply(M, X[:, c]) read as
// float64. Rule: a lazy closure k (C +- C^T) whose single products take the closure's bit kernel
// (the conditions of that path in matrix_vector_multiply: real k below 2^30 and a float64
// product, no window, no view rule above it applying) is multiplied in one pass over its bits for
// all w vectors (cpu::closure_block_multiply), at any size and width, with the sums asked
// for: BlockSums::Exact gives each column bit for bit; OneDigit rounds each value to one digit of
// its column first (the Krylov products: normalized vectors, as fast as double sums; issue #8,
// PR 15's measurements: eigenvalues unchanged to ~14 digits). Every other matrix, and the closure
// outside that contract, column by column.
static bool closure_product_rule(const MatrixBase& m) {
    return cls::lazy_closure(m) && !m.is_subview() &&
           promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(), DataType::FLOAT64).result_dtype ==
               DataType::FLOAT64 &&
           !view_leaves_range(m) && !factor_not_finite(m) && cpu::closure_product_ok(m);
}
// Where the eigensolver takes blocks of several vectors: the closure from 32,768 columns.
static bool closure_block_rule(const MatrixBase& m) {
    return closure_product_rule(m) && cpu::closure_block_ok(m);
}

static std::atomic<uint64_t> g_block_width{0};  // set_block_width: 0 automatic, else 1, 4, 8 or 16

uint64_t set_block_width(uint64_t w) {
    if (w != 0 && w != 1 && w != 4 && w != 8 && w != 16) throw std::invalid_argument("block width: 0 (automatic), 1, 4, 8 or 16");
    return g_block_width.exchange(w);
}

static std::atomic<double> g_eigen_check_offset{0.0};  // set_eigen_check_offset

double set_eigen_check_offset(double offset) { return g_eigen_check_offset.exchange(offset); }

double eigen_check_offset() { return g_eigen_check_offset.load(std::memory_order_relaxed); }

// Where the eigensolver multiplies blocks by the panel product (cpu::block_product): stored
// float64 or integer classes read in float64, as their single products are (not float32, whose
// products are float32's; not a view whose factor takes its values out of range).
static bool stored_block_rule(const MatrixBase& m) {
    return !cls::lazy_closure(m) && !block::grid_of(m) && !pending_product_view(m) && !view_leaves_range(m) &&
           !factor_not_finite(m) &&
           promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(), DataType::FLOAT64).result_dtype ==
               DataType::FLOAT64 &&
           cpu::block_product_ok(m);
}

static constexpr uint64_t kWideBlockBytes = uint64_t{8000} * 1000 * 1000;  // 8 GB stored: 16-wide blocks

uint64_t matrix_block_width(const MatrixBase& m) {
    if (!closure_block_rule(m) && !stored_block_rule(m)) return 1;
    const uint64_t w = g_block_width.load();
    if (w) return w;
    // 4 by default: out of core a 4-wide pass of a closure costs a single pass (the disk is the
    // limit) and an 8-wide one 1.4-1.5, so 17-18 passes of width 4 beat 13-14 of width 8 (n = 10^6,
    // 10 cores: BLOCK_EIGENSOLVER.md section 6). A stored class reads its storage once for the
    // block's products (528), and from 8 GB stored takes 16: where a pass is a read of the file,
    // 16-wide blocks with a 256 basis need half the passes (row 5, the 8.5 GB packed n = 46,000
    // on 15 GB: 690 s against 1,128), and in memory a pass costs about four times the work (n =
    // 30,000 in RAM: 60 s against 29; on a machine that holds such a matrix, that is the price).
    // A fact of the matrix, never of the machine: the values (to rounding) depend on the width.
    if (const auto mp = m.shared_mapper();
        mp && !mp->is_pending() && stored_block_rule(m) && mp->get_data_size() >= kWideBlockBytes)
        return 16;
    return 4;
}

void matrix_block_multiply(const MatrixBase& m, const double* x, uint64_t w, double* y, BlockSums sums) {
    const uint64_t n = m.rows();
    if (m.rows() != m.cols()) throw std::invalid_argument("matrix_block_multiply: matrix must be square");
    const int parts = sums == BlockSums::Exact ? exact::kMaxParts : exact::kOneDigit;
    if (closure_product_rule(m) && cpu::closure_block_multiply(m, x, w, y, parts)) return;
    // A stored class: one read of its panels for the w products (OneDigit: to rounding).
    if (sums == BlockSums::OneDigit && w > 1 && stored_block_rule(m) && cpu::block_product(m, x, w, y)) return;
    DenseVector<double> xv(n, std::string());
    std::vector<double> col(n);
    for (uint64_t c = 0; c < w; ++c) {
        for (uint64_t i = 0; i < n; ++i) xv.data()[i] = x[i * w + c];
        const auto out = matrix_vector_multiply(m, xv);
        read_rows(*as_row_matrix(*out), 0, 1, col.data());
        for (uint64_t i = 0; i < n; ++i) y[i * w + c] = col[i];
    }
}

// A bit operator M times a thin X (at most 64 columns), M @ X, or X @ M = (M^T X^T)^T: the columns
// of X (their real and imaginary parts, side by side) through one pass over the bits for up to 16
// columns, exact sums (each column as M's matrix-vector product gives it), then M's factor L. M is
// a lazy closure L (C +- C^T) (real: D = (C - C^T) / 2, or complex with zero cells: the
// Pauli-Jordan operator iD; matrix_block_multiply, M^T = s M) or a bit matrix C in either
// orientation (order::product). The general product wrote M out dense, n^2 x 8-16 bytes (iD @ X
// at n = 20,000, four columns: 25 s, four matrix-vector products 0.26 s; C @ X at 10,000: 0.8 GB
// and 30x C @ v). Null: not this case (a float64 / complex128 result, finite X, no window).
std::unique_ptr<MatrixBase> closure_block_product(const MatrixBase& a, const MatrixBase& b) {
    using Z = std::complex<double>;
    // Bits: a bool matrix whose relation the order layer has (stored or pending bits), or a cast
    // view L C over one (k * C, C cast to a grid's dtype; not materialized, no diagonal shift),
    // with its value L where a bit is set.
    struct Bits {
        std::shared_ptr<const order::Relation> rel;
        Z L{1.0, 0.0};
    };
    auto bits_of = [](const MatrixBase& m) -> Bits {
        if (m.is_subview() || cls::closure(m)) return {};
        if (m.get_data_type() == DataType::BIT)
            return m.get_scalar() == Z(1.0, 0.0) ? Bits{order::relation_of(m)} : Bits{};  // (a bool view holds no other factor)
        const BitView* bv = cls::bit_view(m);
        if (!bv || bv->is_materialized()) return {};
        const BitView::Cells cells = bv->cells();
        const Z L = view_value(cells.one, m.get_scalar(), m.is_conjugated());
        if (cells.zero != Z(0.0, 0.0) || cells.diag || !std::isfinite(L.real()) || !std::isfinite(L.imag())) return {};
        return Bits{order::relation_of(bv->bits()), L};
    };
    const bool left = cls::lazy_closure(a) != nullptr || (!cls::lazy_closure(b) && bits_of(a).rel);
    const MatrixBase& m = left ? a : b;
    const MatrixBase& x = left ? b : a;
    const BitClosureMatrix* cl = cls::lazy_closure(m);
    const Bits bm = cl ? Bits{} : bits_of(m);
    const auto& rel = bm.rel;
    if ((!cl && !rel) || cls::closure(x) || bits_of(x).rel || m.is_subview() || (cl && m.is_transposed()) || m.rows() == 0 ||
        m.cols() == 0)
        return nullptr;
    if (cl && m.rows() != m.cols()) return nullptr;
    const uint64_t n = left ? m.rows() : m.cols(), nx = left ? m.cols() : m.rows(), w = left ? x.cols() : x.rows();
    if (w == 0 || w > 64) return nullptr;
    // (Two integer or bit operands have an integer product, and some pairs none: int8 and uint64.)
    if (is_integer_or_bit(a.get_data_type()) && is_integer_or_bit(b.get_data_type())) return nullptr;
    const DataType rd = promotion::resolve(promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type()).result_dtype;
    if (rd != DataType::FLOAT64 && rd != DataType::COMPLEX_FLOAT64) return nullptr;
    // M as L times a unit operator U whose products take one pass over the bits.
    Z L(1.0, 0.0);
    std::optional<BitClosure<double>> own;
    const MatrixBase* unit = &m;
    if (rel) {
        // (A structured X keeps the general rules, whose result keeps the implied structure:
        // C @ U is triangular.)
        if (x.get_structure() != Structure::DENSE) return nullptr;
        L = bm.L;
        if (rd == DataType::FLOAT64 && L.imag() != 0.0) return nullptr;
    } else if (!closure_product_rule(m)) {
        if (m.get_data_type() != DataType::COMPLEX_FLOAT64) return nullptr;
        const BitView::Cells cells = cl->cells();
        if (cells.zero != Z(0.0, 0.0)) return nullptr;
        L = view_value(cells.one, cl->get_scalar(), cl->is_conjugated());
        if (!std::isfinite(L.real()) || !std::isfinite(L.imag())) return nullptr;
        own.emplace(cl->bits(), cl->sign(), 1.0, 0.0);
        unit = &*own;
        if (!closure_product_rule(*unit)) return nullptr;
    }
    // X as nx x w (X^T for X @ M), its values.
    std::vector<Z> xv(nx * w);
    if (left) read_rows(x, 0, nx, xv.data());
    else read_rows(*x.transpose(), 0, nx, xv.data());
    bool imag = false;
    for (const Z& z : xv) {
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) return nullptr;  // (0 * inf: the general rules)
        imag |= z.imag() != 0.0;
    }
    const uint64_t W = imag ? 2 * w : w;  // [re | im] a row
    constexpr uint64_t kChunk = 16;
    std::vector<double> y(n * W);
    {
        std::vector<double> xc(nx * kChunk), yc(n * kChunk);
        for (uint64_t c0 = 0; c0 < W; c0 += kChunk) {
            const uint64_t cw = std::min(kChunk, W - c0);
            for (uint64_t i = 0; i < nx; ++i)
                for (uint64_t c = 0; c < cw; ++c) {
                    const uint64_t col = c0 + c;
                    const Z& z = xv[i * w + (col < w ? col : col - w)];
                    xc[i * cw + c] = col < w ? z.real() : z.imag();
                }
            // (Bits: M X untransposed is the gather over M's stored rows; X M = (M^T X^T)^T flips.)
            if (rel) order::product<double>(*rel, m.is_transposed() != !left, xc.data(), cw, yc.data());
            else matrix_block_multiply(*unit, xc.data(), cw, yc.data(), BlockSums::Exact);
            for (uint64_t i = 0; i < n; ++i)
                for (uint64_t c = 0; c < cw; ++c) y[i * W + c0 + c] = yc[i * cw + c];
        }
    }
    // M @ X = L (U X); X @ M = s (M X^T)^T.
    const double s = left || rel ? 1.0 : static_cast<double>(cl->sign());
    const uint64_t rows = left ? n : w, cols = left ? w : n;
    auto at = [&](uint64_t i, uint64_t j) { return left ? i * W + j : j * W + i; };  // (i, j) of the result in y
    std::unique_ptr<MatrixBase> out;
    if (rd == DataType::FLOAT64) {
        auto o = std::make_unique<DenseMatrix<double>>(rows, cols, std::string());
        for (uint64_t i = 0; i < rows; ++i)
            for (uint64_t j = 0; j < cols; ++j) o->data()[i * cols + j] = s * L.real() * y[at(i, j)];
        out = std::move(o);
    } else {
        auto o = std::make_unique<DenseMatrix<Z>>(rows, cols, std::string());
        const bool unit_l = L == Z(1.0, 0.0);
        for (uint64_t i = 0; i < rows; ++i)
            for (uint64_t j = 0; j < cols; ++j) {
                const uint64_t k = at(i, j);
                const Z v(y[k], imag ? y[k + w] : 0.0);
                o->data()[i * cols + j] = s * (unit_l ? v : scalar::multiply(L, v));
            }
        out = std::move(o);
    }
    debug_trace::set_last("cpu.matmul.closure_block");
    return out;
}

std::unique_ptr<VectorBase> vector_matrix_multiply(const VectorBase& v, const MatrixBase& m) {
    if (block::grid_of(m) && v.size() == m.rows()) {  // a grid: v as a 1 x n matrix times it, gathered
        const auto p = block::matmul(*as_row_matrix(v), m);
        return as_vector(convert(*p, p->get_data_type()), v.is_transposed());
    }
    if (v.size() != m.rows()) throw std::invalid_argument("Vector size must match matrix rows");
    const core::Plan plan(matvec_cost(m, v, true));
    // x @ (k C) = ((k C)^T x)^T: the scaled bit matrix's own rule on its transpose (the general
    // integer product would write k C out dense).
    if (int_cast_view(m)) {
        if (auto r = scaled_bit_int_matvec(*m.transpose(), v)) {
            r->set_transposed(v.is_transposed());
            return r;
        }
    }
    if (auto r = rect_identity_product(m, v, true)) return r;
    if (uint64_with_signed(v.get_data_type(), m.get_data_type()))  // (dot's comment)
        return as_vector(dispatch_matmul(*as_row_matrix(v), m), v.is_transposed());
    if (auto r = bit_split_product(m, v, true)) return r;
    if (auto r = real_complex_product(m, v, true)) return r;
    if (auto r = single_precision_product(m, v, true)) return r;
    if (auto r = nonfinite_product(m, v, true)) return r;
    if (auto out = rows_product(m, v, true)) return out;
    if (auto out = lazy_sum_product(m, v, true)) return out;
    if (auto out = lazy_selection_product(m, v, true)) return out;
    // A pending product: v (A @ B) = (v A) B (as matrix_vector_multiply).
    if (const auto p = pending_product_view(m)) {
        auto mv = [](DataType x, DataType y) {
            return promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, x, y).result_dtype;
        };
        const DataType r = (lazy_float(m.get_data_type()) || lazy_float(v.get_data_type()))
                               ? mv(m.get_data_type(), v.get_data_type()) : DataType::UNKNOWN;
        if (lazy_float(r) && mv(p->right->get_data_type(), mv(p->left->get_data_type(), v.get_data_type())) == r) {
            std::unique_ptr<VectorBase> sv;
            if (p->factor != std::complex<double>(1.0, 0.0)) sv = scaled_vector_view(v, p->factor);
            if (sv || p->factor == std::complex<double>(1.0, 0.0)) {
                auto x = vector_matrix_multiply(sv ? *sv : v, *p->left);
                auto out = vector_matrix_multiply(*x, *p->right);
                out->set_transposed(v.is_transposed());
                debug_trace::set_last("lazy.vecmat");
                return out;
            }
        }
    }
    if (auto out = measured_packed_product(m, v, true)) return out;
    if (const auto w = half_view_values(m, v)) return vector_matrix_multiply(v, *w);
    // A structured view whose factor takes its values out of range: its values first (as
    // matrix_vector_multiply; column sums of T * inf).
    if (m.get_structure() != Structure::DENSE && !m.is_subview() && (view_leaves_range(m) || factor_not_finite(m))) {
        auto w = convert(m, m.get_data_type(), Keep::Structure);
        if (!factor_not_finite(*w)) return vector_matrix_multiply(v, *w);
    }
    if (carried_factor(m) || carried_vector_factor(v))
        return with_carried_check(m, v, [](const MatrixBase& x, const VectorBase& y) { return vector_matrix_multiply(y, x); });
    // Dense float / complex: v @ M = M^T v, one ?gemv on the transposed view (O(1)).
    if (m.get_structure() == Structure::DENSE && !m.is_subview() && lazy_float(m.get_data_type()) &&
        v.get_data_type() == m.get_data_type()) {
        if (auto out = dense_gemv_rule(*m.transpose(), v)) {
            out->set_transposed(v.is_transposed());
            return out;
        }
    }
    // A closure C +- C^T is its own transpose up to sign (M^T = M, or -M for C - C^T, whatever
    // its view flags): v @ M = +-(M v), the closure's bit kernel (not written out as an
    // n x n float64 matrix).
    if (cls::lazy_closure(m)) {
        std::unique_ptr<VectorBase> out = matrix_vector_multiply(m, v);
        if (m.get_structure() == Structure::ANTISYMMETRIC) out = negate(*out);
        out->set_transposed(v.is_transposed());
        return out;
    }
    // v @ M = (M^T v)^T: the bit and structured matrix-vector rules above on the transposed view.
    {
        const Structure st = m.get_structure();
        const DataType rd = promotion::resolve(promotion::BinaryOp::MatrixVectorMultiply, m.get_data_type(),
                                               v.get_data_type()).result_dtype;
        if (auto out = bit_matvec_rule(*m.transpose(), v, rd)) {
            out->set_transposed(v.is_transposed());
            return out;
        }
        // (float32 / complex64 results too: the packed single-precision kernel; v @ S of a float32
        // symmetric S is far slower through the general product.)
        // (Half-precision results too, dense included: matrix_vector_multiply's half rule; and
        // dense storage of another dtype than v's: its stored rows read once, a panel at a time,
        // where the general product wrote the whole matrix out in the result's dtype and read it
        // back past the memory: catalog 555.)
        const bool half = rd == DataType::FLOAT16 || rd == DataType::COMPLEX_FLOAT16;
        const bool mixed = st == Structure::DENSE && m.get_data_type() != v.get_data_type();
        if (((st != Structure::DENSE && st != Structure::IDENTITY) || ((half || mixed) && st == Structure::DENSE)) &&
            m.rows() > 0 &&
            (rd == DataType::FLOAT64 || rd == DataType::COMPLEX_FLOAT64 || rd == DataType::FLOAT32 ||
             rd == DataType::COMPLEX_FLOAT32 || half) &&
            cls::closure(m) == nullptr) {
            auto out = matrix_vector_multiply(*m.transpose(), v);
            out->set_transposed(v.is_transposed());
            return out;
        }
    }
    if (auto out = int_matvec_rule(*m.transpose(), v)) {  // v @ M = (M^T v)^T
        out->set_transposed(v.is_transposed());
        return out;
    }
    auto row = as_row_matrix(v);  // 1 x n
    // NumPy's shapes: (k,) @ (k, n) is 1-D (n,); a transposed (1, k) vector gives the (1, n) row.
    // (ndarray @ M and pc.dot give (n,).)
    return as_vector(dispatch_matmul(*row, m), v.is_transposed());
}

}  // namespace pycauset
