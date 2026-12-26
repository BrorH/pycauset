// Matrix products: the lazy product views, the dispatch and the kernels behind matmul.
#include "pycauset/core/PromotionResolver.hpp"
#include "pycauset/math/BlockOps.hpp"
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/Destination.hpp"
#include "pycauset/core/Stored.hpp"
#include "LinearAlgebraShared.hpp"
#include "../compute/ooc/Panels.hpp"      // kPanelBytes
#include "../compute/ooc/TiledGemm.hpp"  // gemm_grid
#include <cstring>
#include "pycauset/math/DtypeRules.hpp"
#include "pycauset/math/EntryPlan.hpp"
#include "pycauset/math/Gather.hpp"

namespace pycauset {

namespace {
bool mm_int(DataType d) { return is_integer_or_bit(d) && d != DataType::BIT; }

// The kernels' own scalar handling: the factor of a float operand is folded into the result
// scalar; integer kernels take factor 1 (an integer view factor is written out, so overflow
// and wrapping are decided on the values NumPy sees).
bool mm_factor_ok(const MatrixBase& m) {
    const std::complex<double> s = m.get_scalar();
    const DataType d = m.get_data_type();
    if (is_complex_dtype(d)) return !m.is_conjugated();
    if (mm_int(d) || d == DataType::BIT) return s == std::complex<double>(1.0, 0.0);
    return s.imag() == 0.0;
}

// Dense kernel contract (cpu::matmul): DenseMatrix<c>, factor as above; a window only of a BLAS
// dtype (BLAS reads it with its base's stride; the integer kernels read whole storage).
bool mm_dense_ready(const MatrixBase& m, DataType c) {
    // (A conjugated complex operand too: the dense kernel passes BLAS's conj op.)
    const bool conj_ok = (c == DataType::COMPLEX128 || c == DataType::COMPLEX64) && m.is_conjugated();
    return m.get_structure() == Structure::DENSE && m.get_data_type() == c && (!m.is_subview() || is_blas_dtype(c)) &&
           (mm_factor_ok(m) || conj_ok);
}

// An operand as DenseMatrix<c> for the dense kernel: nullptr when it is one already. A packed
// operand (a triangle, the symmetric family) of dtype c with a finite factor (real for a real
// dtype) or conjugated is written out from its stored values (the one-pass rule, convert's
// packed copy) and keeps the factor and the conjugation as the dense view's, folded by the
// kernel as a dense operand's are; applying them element by element would take the generic
// route, several times slower.
static std::unique_ptr<MatrixBase> mm_dense_operand(const MatrixBase& x, DataType c) {
    if (mm_dense_ready(x, c)) return nullptr;
    const Structure st = x.get_structure();
    const std::complex<double> f = x.get_scalar();
    const bool cx = is_complex_dtype(c);
    const bool conj = cx && x.is_conjugated();
    if ((st == Structure::TRIANGULAR || is_symmetric_family(st)) && x.get_data_type() == c &&
        (cx || is_real_float_dtype(c)) && !x.is_subview() && std::isfinite(f.real()) && std::isfinite(f.imag()) &&
        (cx || f.imag() == 0.0) && (f != std::complex<double>(1.0, 0.0) || conj)) {
        auto cl = x.clone();
        std::unique_ptr<MatrixBase> raw(static_cast<MatrixBase*>(cl.release()));
        raw->set_scalar(1.0);
        raw->set_conjugated(false);
        auto d = convert(*raw, c);
        if (d->get_structure() == Structure::DENSE && d->get_scalar() == std::complex<double>(1.0, 0.0) &&
            !d->is_conjugated()) {
            d->set_scalar(f);
            d->set_conjugated(conj);
            if (mm_dense_ready(*d, c)) return d;
        }
    }
    return convert(x, c);
}

// The dense kernel's result, m x n of dtype c: the call's destination when it is one (a save's
// payload section, an out=), else new storage. A BLAS product (float and complex, m, n > 1,
// k > 0: ?gemm with beta = 0) writes every element: RAM storage is not zeroed first (42 us of a
// 400 us float32 product at n = 384; NumPy's result is not zeroed either).
// `st`: DENSE, or the symmetric / Hermitian class of a product known to have it (the BLAS dtypes:
// the dense kernel writes its packed upper triangle, every element).
static std::unique_ptr<MatrixBase> mm_dense_result(core::Destination::Aside& dest, const MatrixBase& a,
                                                   const MatrixBase& b, uint64_t m, uint64_t n, DataType c, Structure st) {
    const uint64_t k = a.cols();
    const bool whole = is_blas_dtype(c) && ((m > 1 && n > 1 && k > 0) || st != Structure::DENSE);
    const MatrixBase* operands[] = {&a, &b};
    if (auto out = dest.take(m, n, c, st, false, whole, operands)) return out;
    std::optional<UninitializedStorage> u;
    if (whole) u.emplace();
    return ObjectFactory::create_matrix(m, n, c, st);
}

// Triangular kernel contract: upper TriangularMatrix<r>, no window, factor as above (a
// conjugated complex triangle too: the kernel passes BLAS's conj op, as the dense kernel does).
bool mm_triangular_ready(const MatrixBase& m, DataType r) {
    // A cast view k * C is triangular but not the kernels' TriangularMatrix<r>: converted first.
    const bool conj_ok = (r == DataType::COMPLEX128 || r == DataType::COMPLEX64) && m.is_conjugated();
    return m.get_structure() == Structure::TRIANGULAR && m.get_data_type() == r && !m.is_subview() &&
           !m.is_transposed() && (mm_factor_ok(m) || conj_ok) && cls::bit_view(m) == nullptr;
}

bool mm_has_triangular_kernel(DataType r) {
    return r == DataType::FLOAT64 || r == DataType::FLOAT32 || r == DataType::COMPLEX128 ||
           r == DataType::COMPLEX64 || mm_int(r);
}

// The triangular kernels' result: TriangularMatrix<r> from the catalogue (a
// per-dtype switch repeated it).
std::unique_ptr<MatrixBase> mm_make_triangular(DataType r, uint64_t n, bool diag) {
    return ObjectFactory::create_matrix(n, n, r, Structure::TRIANGULAR, "", MatrixOptions{diag});
}

// R2's operands: bit-packed, plain or transposed, dense or triangular, a factor the kernels take.
bool mm_bit_ready(const MatrixBase& x) {
    return x.get_data_type() == DataType::BIT && !x.is_subview() && mm_factor_ok(x) &&
           (x.get_structure() == Structure::DENSE || x.get_structure() == Structure::TRIANGULAR);
}

// The causal path count C @ C': strict upper bit triangles (the path-count kernel).
bool mm_path_count_pair(const MatrixBase& a, const MatrixBase& b) {
    return mm_bit_ready(a) && mm_bit_ready(b) && a.get_structure() == Structure::TRIANGULAR &&
           b.get_structure() == Structure::TRIANGULAR && !a.is_transposed() && !b.is_transposed() &&
           !cls::stored_diagonal(a) && !cls::stored_diagonal(b);
}

// Value bounds: a path count of strict n x n triangles is at most n - 2 (the
// elements strictly between i and j), so C @ C is int8 / int16 / int32 by n: half the memory of
// int32 up to n = 32,769 (VALUE_BOUNDS.md's example).
DataType path_count_dtype(uint64_t n) {
    const int128 hi = n >= 2 ? static_cast<int128>(n) - 2 : 0;
    return exact_int_dtype(IntRange{0, hi}, promotion::kCounted);
}

}  // namespace

// A product value as the element type E of a diagonal result (every offered dtype): the rulebook's
// cast of a complex128 (Rules<E>::from_complex); an exact integer value as it is.
template <typename E>
static E diag_elem_from_int(int128 v) {
    if constexpr (rules::Rules<E>::is_int) return static_cast<E>(v);
    else return rules::Rules<E>::from_complex(std::complex<double>(static_cast<double>(v), 0.0));
}

std::unique_ptr<MatrixBase> dispatch_matmul(const MatrixBase& a, const MatrixBase& b);

// An integer matrix product computed exactly: each element's sum in 128 bits, every product and
// partial sum checked, stored in `target` (OverflowError past it). b is read whole as int64 (its
// own size), a a block of rows at a time. O(n k m) 128-bit steps: for the corners the fast
// kernels cannot take (a uint64 result from negative operands), not for speed.
static std::unique_ptr<MatrixBase> int_matmul_exact(const MatrixBase& a, const MatrixBase& b, DataType target) {
    const uint64_t n = a.rows(), k = a.cols(), m = b.cols();
    // The call's plan before anything is made: b's int64 copy claimed as working memory, the
    // result placed by the claim.
    const MatrixBase* in[] = {&a, &b};
    const core::Plan plan = entry_plan("matmul", in, result_bytes_of(n, m, target, Structure::DENSE), true,
                                       k * m * sizeof(int64_t));
    std::vector<int64_t> bv(k * m);
    if (k * m != 0) read_rows(b, 0, k, bv.data());
    const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
    auto out = ObjectFactory::create_matrix(n, m, target, Structure::DENSE);
    std::atomic<bool> overflow{false};
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 15) / std::max<uint64_t>(k, 1));
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (rules::Rules<T>::is_int) {
            io::write_rows<T>(*out, k * m, [&](uint64_t b0, uint64_t b1, T* o) {
                const core::PoolScratch<int64_t> av_buf(std::min(block, b1 - b0) * k);  // (a block's rows, the pool's)
                int64_t* av = av_buf.get();
                const core::PoolScratch<int128> acc_buf(m);
                int128* acc = acc_buf.get();
                uint64_t i0 = b0;  // av's first row
                for (uint64_t i = b0; i < b1 && !overflow.load(std::memory_order_relaxed); ++i) {
                    if ((i - b0) % block == 0 && k != 0) read_rows(a, i0 = i, std::min(b1, i + block), av);
                    std::fill(acc, acc + m, int128{0});
                    for (uint64_t t = 0; t < k; ++t) {
                        const int64_t raw = av[(i - i0) * k + t];
                        if (raw == 0) continue;
                        const int128 x = ua ? int128{static_cast<uint64_t>(raw)} : int128{raw};
                        const int64_t* brow = bv.data() + t * m;
                        for (uint64_t j = 0; j < m; ++j) {
                            const int128 y = ub ? int128{static_cast<uint64_t>(brow[j])} : int128{brow[j]};
                            int128 p;
                            if (mul_overflow(x, y, &p) || add_overflow(acc[j], p, &acc[j])) {
                                overflow = true;
                                return;
                            }
                        }
                    }
                    for (uint64_t j = 0; j < m; ++j) {
                        if (bounded_int_dtype(IntRange{acc[j], acc[j]}, target) != target) {
                            overflow = true;
                            return;
                        }
                        o[(i - b0) * m + j] = static_cast<T>(acc[j]);
                    }
                }
            });
        }
    });
    if (overflow) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    debug_trace::set_last("cpu.matmul.int_exact");
    return out;
}

// Value bounds: an integer product's entries lie in k x the operands' corner
// products (k the inner dimension). When NumPy's dtype cannot hold that range, the integer
// operands are widened to the bounds-chosen dtype (bool operands stay packed bits: their
// kernels take any integer result), and past 64 bits to int64 / uint64, where the kernels'
// exact accumulation raises OverflowError on an actual overflow (not for any result
// outside NumPy's dtype: int8 @ int8 with entries past 127 is widened). bool @ bool keeps its
// int32 count.
static std::unique_ptr<MatrixBase> bounded_matmul(const MatrixBase& a, const MatrixBase& b, DataType r) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (!is_int_dtype(r) || (da == DataType::BIT && db == DataType::BIT)) return nullptr;
    if (!is_integer_or_bit(da) || !is_integer_or_bit(db)) return nullptr;
    if (a.cols() == 0) return nullptr;
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return nullptr;
    DataType target = product_int_dtype(*ra, *rb, a.cols(), r);
    // uint64 (a non-negative product past int64) from a negative operand: the operands cannot be
    // widened to uint64 (a negative one would wrap), and int64 does not hold the result. Exact in
    // 128 bits per element ([[-2^33]] @ [[-2^30]] = 2^63 is exact, not a "does not fit" error).
    if (target == DataType::UINT64 && (ra->lo < 0 || rb->lo < 0)) return int_matmul_exact(a, b, target);
    if (target == r) return nullptr;  // NumPy's dtype holds it, or already 64-bit: the kernels' check decides
    auto keep = [](const MatrixBase& m) {
        auto c = m.clone();
        return std::unique_ptr<MatrixBase>(static_cast<MatrixBase*>(c.release()));
    };
    const auto wa = da == DataType::BIT ? keep(a) : widen(a, target);
    const auto wb = db == DataType::BIT ? keep(b) : widen(b, target);
    return dispatch_matmul(*wa, *wb);
}

// The cap of nonnegative_int_power's intermediate powers: a stored cap means "at least the cap".
static constexpr uint64_t kPowerCap = ~uint64_t{0};

// Kernel contract: x, y and z are the row-major storage of plain dense n x n uint64 matrices,
// x and y of non-negative values each min(exact, cap), z all zero on entry. Writes
// z = min(X Y, cap) = min(exact X Y, cap): an exact entry that reaches the cap has either only
// exact terms (their sum reaches it) or a capped factor times a factor of at least 1. Rows in
// parallel, each written by one thread. `upper`: both are upper triangular (zero below the
// diagonal), so row i reads k >= i and column j >= k only.
static void capped_product(const uint64_t* x, const uint64_t* y, uint64_t* z, uint64_t n, bool upper) {
    ParallelFor(0, n, [&](size_t i) {
        uint64_t* zi = z + i * n;
        for (uint64_t k = upper ? i : 0; k < n; ++k) {
            const uint64_t xik = x[i * n + k];
            if (xik == 0) continue;
            const uint64_t* yk = y + k * n;
            for (uint64_t j = upper ? k : 0; j < n; ++j) {
                if (yk[j] == 0 || zi[j] == kPowerCap) continue;
                int128 p;
                if (mul_overflow(int128{xik}, int128{yk[j]}, &p) || p >= int128{kPowerCap - zi[j]}) zi[j] = kPowerCap;
                else zi[j] += static_cast<uint64_t>(p);
            }
        }
    });
}

// matrix_power's integer path past the value bound (DType System §5.1). Squaring through matmul
// raises OverflowError when an intermediate power passes 64 bits though the result fits: a
// 70-element chain's C^32 holds binom(68, 31) ~ 2.8e19 at its corner while C^68 is at most 68
// and C^70 is zero (the large counts are only ever multiplied by zeros). Here every intermediate
// power is capped (capped_product), so the result is exact wherever it fits the 64-bit family
// (int64; uint64 for unsigned operands; an entry of exactly 2^64 - 1 counts as past uint64) and
// OverflowError otherwise. Taken only for a non-negative integer or bool square matrix whose
// bound n^(e-1) max^e passes that family (nullptr otherwise: no product of the squaring can
// overflow then), and not for diagonal or identity classes (their powers are elementwise: no
// intermediate exceeds the result). The operand and the intermediate powers are uint64 storage
// (temporary matrices, placed like any new object: Adding Operations §7). The dtype is the
// value-bounds one of the result's exact range (no narrower than NumPy's matmul dtype); dense,
// or triangular for a plain upper triangular operand.
std::unique_ptr<MatrixBase> nonnegative_int_power(const MatrixBase& a, uint64_t e) {
    const DataType da = a.get_data_type();
    const Structure s = a.get_structure();
    const uint64_t n = a.rows();
    if (e < 2 || n == 0 || a.cols() != n || !is_integer_or_bit(da)) return nullptr;
    if (s == Structure::DIAGONAL || s == Structure::IDENTITY) return nullptr;
    const auto r = int_range(a);
    if (!r || r->lo < 0 || r->hi == 0) return nullptr;
    // A non-negative result passing int64 is uint64 (R1's rule, as squaring's products give).
    const uint64_t top = kPowerCap - 1;
    int128 bound = r->hi, step = 0;
    bool past = bound > int128{top} || mul_overflow(int128{n}, r->hi, &step);
    if (!past && step > 1)
        for (uint64_t k = 1; k < e && !past; ++k) past = mul_overflow(bound, step, &bound) || bound > int128{top};
    if (!past) return nullptr;

    debug_trace::set_last("matrix_power.capped");
    // The call's plan before its first matrix: the uint64 copy of a, the running power and the
    // product being made live together (three n x n uint64 storages), placed once by its claim.
    const MatrixBase* in[] = {&a};
    const core::Plan plan = entry_plan("matrix_power", in, 3 * result_bytes_of<uint64_t>(n, n, Structure::DENSE));
    const bool upper = s == Structure::TRIANGULAR && !a.is_transposed() && !a.is_subview();
    auto words = [](const MatrixBase& m) { return static_cast<const DenseMatrix<uint64_t>&>(m).data(PYCAUSET_READ); };
    auto product = [&](const MatrixBase& x, const MatrixBase& y) {
        auto z = std::make_unique<DenseMatrix<uint64_t>>(n, n, std::string());  // zeroed
        capped_product(words(x), words(y), z->data(PYCAUSET_RAW), n, upper);
        return z;
    };
    // a's logical values (>= 0, below 2^64: exact in uint64) as plain dense storage.
    std::shared_ptr<MatrixBase> base = convert_to<uint64_t>(a), result;
    for (uint64_t m = e;;) {
        if (m & 1) result = result ? std::shared_ptr<MatrixBase>(product(*result, *base)) : base;
        m >>= 1;
        if (m == 0) break;
        base = product(*base, *base);
    }
    const uint64_t* rv = words(*result);
    uint64_t lo = top, hi = 0;
    for (uint64_t k = 0; k < n * n; ++k) {
        const uint64_t x = rv[k];
        if (x > top)
            throw std::overflow_error("matrix_power: an entry of the result passes 2**64 - 1, past uint64 (PyCauset does not wrap)");
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    const DataType numpy_r = promotion::resolve(promotion::BinaryOp::Matmul, da, da).result_dtype;
    const DataType dt = exact_int_dtype(IntRange{int128{lo}, int128{hi}}, numpy_r);
    auto out = convert(*result, dt);
    if (upper) return pack_as(*out, Structure::TRIANGULAR, cls::stored_diagonal(a));
    return out;
}

// ---- Lazy products (LAZY.md L3, "deferred storage")
// A product the planner takes is returned at once as the eager result's class with pending
// storage: the first read of its elements computes them by matmul_now (the eager path), once.
// Matrix-vector products, sum, trace and diagonal read the recipe instead (A (B x), ...).
static std::unique_ptr<MatrixBase> matmul_now(const MatrixBase& a, const MatrixBase& b);

namespace {

// The planner: the class the eager product has, for the products L3.1 makes lazy; nothing
// otherwise (eager). A pure function of the expression (LAZY.md §3 rule 1).
struct ProductPlan {
    Structure structure;
    DataType dtype;
};

std::optional<ProductPlan> plan_lazy_product(const MatrixBase& a, const MatrixBase& b) {
    if (!lazy_enabled().load()) return std::nullopt;
    const uint64_t m = a.rows(), n = b.cols();
    // Small products: the bookkeeping costs more than it saves (LAZY.md §6); a matrix-vector
    // shaped product (n = 1) is consumed at once.
    if (std::min(m, n) < 16 || m * n < (uint64_t{1} << 16)) return std::nullopt;
    const DataType da = a.get_data_type(), db = b.get_data_type();
    // (Only these operand dtypes; the resolver is asked after: it raises for some integer pairs,
    // which the eager path handles first.)
    if (!(lazy_float(da) && lazy_float(db)) && !(da == DataType::BIT && db == DataType::BIT)) return std::nullopt;
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, da, db).result_dtype;
    const Structure sa = a.get_structure(), sb = b.get_structure();
    if (lazy_float(da) && lazy_float(db) && lazy_float(r) && sa == Structure::DENSE && sb == Structure::DENSE)
        return ProductPlan{structure::resolve_product_structure(a, b, r).structure, r};  // R5 with c = r
    if (r == DataType::INT32 && mm_path_count_pair(a, b))
        return ProductPlan{Structure::TRIANGULAR, path_count_dtype(m)};  // R2, the path count
    return std::nullopt;
}

std::unique_ptr<MatrixBase> lazy_product(const MatrixBase& a, const MatrixBase& b) {
    const auto plan = plan_lazy_product(a, b);
    if (!plan) return nullptr;
    const int depth = 1 + std::max(recipe_depth(a), recipe_depth(b));
    if (depth > 8) return nullptr;  // deep trees are computed now (LAZY.md §7)
    auto recipe = std::make_shared<ProductRecipe>();
    recipe->a = keep_operand(a);
    recipe->b = keep_operand(b);
    recipe->depth = depth;
    auto out = pending_result(std::move(recipe), plan->structure, plan->dtype, a.rows(), b.cols(), false, "lazy matmul",
                              [](const ProductRecipe& r) { return matmul_now(*r.a, *r.b); });
    debug_trace::set_last("lazy.matmul");
    return out;
}

// Chain ordering (L3.1): a pending (A @ B) times a narrow c is A @ (B @ c) when that costs less
// than computing A @ B (multiply-adds by shape: m k n + m n p against k n p + m k p); a @ (C @ D)
// likewise (a @ C) @ D. Floats only (tier A), and only when both orders give the eager dtype.
std::unique_ptr<MatrixBase> reordered_product(const MatrixBase& a, const MatrixBase& b) {
    const auto pa = pending_product_view(a);
    std::optional<ProductView> pb;
    if (!pa) pb = pending_product_view(b);
    if (!pa && !pb) return nullptr;
    if (!lazy_float(a.get_data_type()) && !lazy_float(b.get_data_type())) return nullptr;  // a float result needs one
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type()).result_dtype;
    if (!lazy_float(r)) return nullptr;
    auto mm = [](DataType x, DataType y) { return promotion::resolve(promotion::BinaryOp::Matmul, x, y).result_dtype; };
    // The factor goes on the other operand as an O(1) view, when that keeps its dtype.
    auto scaled = [](const MatrixBase& x, std::complex<double> s) -> std::unique_ptr<MatrixBase> {
        const DataType dt = x.get_data_type();
        if (!lazy_float(dt) || (s.imag() != 0.0 && !is_complex_dtype(dt)) || (x.is_conjugated() && is_complex_dtype(dt)))
            return nullptr;
        return x.scaled_clone(s);
    };
    if (pa) {
        const MatrixBase& L = *pa->left;
        const MatrixBase& R = *pa->right;
        const double m = double(L.rows()), k = double(L.cols()), n = double(R.cols()), q = double(b.cols());
        if (k * n * q + m * k * q < m * k * n + m * n * q && mm(L.get_data_type(), mm(R.get_data_type(), b.get_data_type())) == r) {
            std::unique_ptr<MatrixBase> sb;
            if (pa->factor != std::complex<double>(1.0, 0.0) && !(sb = scaled(b, pa->factor))) return nullptr;
            auto right = dispatch_matmul(R, sb ? *sb : b);
            auto out = dispatch_matmul(L, *right);
            debug_trace::set_last("lazy.matmul.reordered");
            return out;
        }
    } else {
        const MatrixBase& L = *pb->left;
        const MatrixBase& R = *pb->right;
        const double m = double(a.rows()), n = double(a.cols()), k = double(L.cols()), q = double(R.cols());
        if (m * n * k + m * k * q < n * k * q + m * n * q && mm(mm(a.get_data_type(), L.get_data_type()), R.get_data_type()) == r) {
            std::unique_ptr<MatrixBase> sa;
            if (pb->factor != std::complex<double>(1.0, 0.0) && !(sa = scaled(a, pb->factor))) return nullptr;
            auto left = dispatch_matmul(sa ? *sa : a, L);
            auto out = dispatch_matmul(*left, R);
            debug_trace::set_last("lazy.matmul.reordered");
            return out;
        }
    }
    return nullptr;
}

}  // namespace

namespace {
// The recipe R of m's pending storage, when m reads it whole (no window, no conjugated complex
// view), with m's operands under its transposition: (a, b) as stored, or their transposes.
template <typename R>
std::shared_ptr<const R> pending_recipe(const MatrixBase& m, std::shared_ptr<const MatrixBase>& a,
                                        std::shared_ptr<const MatrixBase>& b) {
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending() || m.is_subview() || (m.is_conjugated() && is_complex_dtype(m.get_data_type())))
        return nullptr;
    auto r = std::dynamic_pointer_cast<const R>(mp->recipe());
    if (!r) return nullptr;
    a = r->a, b = r->b;
    if (m.is_transposed()) {
        a = std::shared_ptr<const MatrixBase>(r->a->transpose());
        if (r->b) b = std::shared_ptr<const MatrixBase>(r->b->transpose());
    }
    return r;
}
}  // namespace

std::optional<ProductView> pending_product_view(const MatrixBase& m) {
    ProductView out;
    if (!pending_recipe<ProductRecipe>(m, out.right, out.left)) return std::nullopt;
    if (!m.is_transposed()) std::swap(out.left, out.right);  // (A @ B)^T = B^T @ A^T
    out.factor = m.get_scalar();
    return out;
}

std::optional<SumView> pending_sum_view(const MatrixBase& m) {
    SumView out;
    const auto r = pending_recipe<ElementwiseRecipe>(m, out.left, out.right);
    if (!r || (r->op != ElementwiseRecipe::Op::Add && r->op != ElementwiseRecipe::Op::Sub)) return std::nullopt;
    out.subtract = r->op == ElementwiseRecipe::Op::Sub;
    out.factor = m.get_scalar();
    return out;
}

namespace {
// The blocks of the eager product's grid (ooc::gemm_grid: row panels by column blocks, each one
// BLAS call, computed by gemm_watched) for a pending dense float product m = left @ right, not
// transposed. Only where every block is one ?gemm of its own shape when called alone too: more than
// one block, no Gram product (its lower blocks are copies of the upper ones), no block a thin or
// one-column call (those take other routines), and a block below the size that would grid it.
struct ProductGrid {
    ProductView pv;
    uint64_t m, n, k, rows, cols;
    uint64_t blocks() const { return ((m + rows - 1) / rows) * ((n + cols - 1) / cols); }
};
std::optional<ProductGrid> product_grid(const MatrixBase& mat) {
    const DataType dt = mat.get_data_type();
    // (A packed result of dense float operands is a Gram product's, declined below with it.)
    if (!lazy_float(dt) || mat.is_transposed()) return std::nullopt;
    auto pv = pending_product_view(mat);
    if (!pv) return std::nullopt;
    const MatrixBase& l = *pv->left;
    const MatrixBase& r = *pv->right;
    const uint64_t m = l.rows(), n = r.cols(), k = l.cols();
    if (k < 2 || n <= static_cast<uint64_t>(ooc::kThinColumns) || block::grid_of(l) || block::grid_of(r) ||
        (l.shared_mapper() && l.shared_mapper() == r.shared_mapper()))
        return std::nullopt;
    uint64_t e = 0;
    visit_dtype(dt, [&](auto tag) { e = sizeof(typename decltype(tag)::type); });
    const bool cx = is_complex_dtype(dt);
    const auto g = ooc::gemm_grid(static_cast<blas_int>(m), static_cast<blas_int>(n), static_cast<blas_int>(k), cx, false, e);
    const uint64_t rows = static_cast<uint64_t>(g.rows), cols = static_cast<uint64_t>(g.cols);
    if (rows >= m && cols >= n) return std::nullopt;  // one call: any part of it is the whole product
    if (n % cols != 0 && n % cols <= static_cast<uint64_t>(ooc::kThinColumns)) return std::nullopt;
    const auto gb = ooc::gemm_grid(g.rows, g.cols, static_cast<blas_int>(k), cx, false, e);
    if (gb.rows < g.rows || gb.cols < g.cols) return std::nullopt;
    return ProductGrid{std::move(*pv), m, n, k, rows, cols};
}
}  // namespace

std::unique_ptr<MatrixBase> pending_product_window(const MatrixBase& mat, const std::vector<uint64_t>& rows, uint64_t c0,
                                                   uint64_t width) {
    const DataType dt = mat.get_data_type();
    const auto mp = mat.shared_mapper();
    const bool exact = is_int_dtype(dt);
    if ((!exact && !lazy_float(dt)) || !mp || !mp->is_pending()) return nullptr;
    if (static_cast<long double>(rows.size()) * width * 4 > static_cast<long double>(mat.rows()) * mat.cols()) return nullptr;
    // A transposed product: the stored product's columns `rows` of rows [c0, c0 + width),
    // transposed (P.T[i, j] read the transposed operands, which have no row window, and computed
    // all of P: 786 ms at n = 6000).
    if (mat.is_transposed()) {
        if (rows.empty()) return nullptr;
        for (uint64_t q = 1; q < rows.size(); ++q)
            if (rows[q] != rows[0] + q) return nullptr;
        const auto plain = mat.transpose();
        if (plain->is_transposed()) return nullptr;
        std::vector<uint64_t> prow(width);
        for (uint64_t q = 0; q < width; ++q) prow[q] = c0 + q;
        auto w = pending_product_window(*plain, prow, rows[0], rows.size());
        return w ? w->transpose() : nullptr;
    }
    if (exact) {
        const auto pv = pending_product_view(mat);
        if (!pv || !scalar::is_exact_int_factor(pv->factor)) return nullptr;
        auto l = window_copy(*pv->left, rows, 0, pv->left->cols());
        std::vector<uint64_t> all(pv->right->rows());
        for (uint64_t i = 0; i < all.size(); ++i) all[i] = i;
        auto r = window_copy(*pv->right, all, c0, width);
        if (!l || !r) return nullptr;
        auto p = dispatch_matmul(*l, *r);
        if (pv->factor != std::complex<double>(1.0, 0.0))
            p = scalar_op(*p, ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(pv->factor.real())));
        if (p->get_data_type() != dt) p = convert(*p, dt, Keep::Dense);
        return p;
    }
    // Floats: the grid's blocks the window touches, each the whole product's call, then the window.
    if (rows.empty() || width == 0) return nullptr;
    for (uint64_t q = 1; q < rows.size(); ++q)
        if (rows[q] != rows[0] + q) return nullptr;
    const auto g = product_grid(mat);
    if (!g) return nullptr;
    const uint64_t r0 = rows[0], r1 = r0 + rows.size(), c1 = c0 + width;
    const uint64_t p_lo = r0 / g->rows, p_hi = (r1 - 1) / g->rows, q_lo = c0 / g->cols, q_hi = (c1 - 1) / g->cols;
    const double touched = double(std::min(g->m, (p_hi + 1) * g->rows) - p_lo * g->rows) *
                           double(std::min(g->n, (q_hi + 1) * g->cols) - q_lo * g->cols);
    if (2.0 * touched > double(g->m) * double(g->n)) return nullptr;  // most of it: compute the product once
    const MatrixBase& l = *g->pv.left;
    const MatrixBase& r = *g->pv.right;
    std::unique_ptr<MatrixBase> out;
    for (uint64_t p = p_lo; p <= p_hi; ++p) {
        const uint64_t b0 = p * g->rows, b1 = std::min(g->m, b0 + g->rows), a0 = std::max(r0, b0), a1 = std::min(r1, b1);
        const auto lp = block::cut(l, b0, b1, 0, g->k);
        for (uint64_t q = q_lo; q <= q_hi; ++q) {
            const uint64_t j0 = q * g->cols, j1 = std::min(g->n, j0 + g->cols), s0 = std::max(c0, j0), s1 = std::min(c1, j1);
            auto block = matmul_now(*lp, *block::cut(r, 0, g->k, j0, j1));
            if (block->get_data_type() != dt) throw std::logic_error("pending_product_window: a block of another dtype");
            std::vector<uint64_t> local(a1 - a0);
            for (uint64_t i = 0; i < local.size(); ++i) local[i] = a0 - b0 + i;
            auto piece = window_copy(*block, local, s0 - j0, s1 - s0);
            if (!piece) throw std::logic_error("pending_product_window: no window of a dense block");
            if (p_lo == p_hi && q_lo == q_hi) {
                out = std::move(piece);
                break;
            }
            if (!out) out = ObjectFactory::create_matrix(rows.size(), width, dt, Structure::DENSE, "");
            std::vector<uint64_t> at(a1 - a0);
            for (uint64_t i = 0; i < at.size(); ++i) at[i] = a0 - r0 + i;
            ScatterValues values;
            values.matrix = piece.get();
            if (!scatter_dense_run(*out, at, s0 - c0, s1 - s0, values))
                throw std::logic_error("pending_product_window: the window is not dense");
        }
    }
    debug_trace::set_last("lazy.matmul.window");
    // The product's factor as its own view's (ViewValue.hpp): the values a window of it reads.
    return g->pv.factor == std::complex<double>(1.0, 0.0) ? std::move(out) : out->scaled_clone(g->pv.factor);
}

std::unique_ptr<MatrixBase> pending_product_element(const MatrixBase& mat, uint64_t i, uint64_t j) {
    const auto mp = mat.shared_mapper();
    const DataType dt = mat.get_data_type();
    if (!mp || !mp->is_pending() || (!is_int_dtype(dt) && !lazy_float(dt))) return nullptr;
    int limit = 64;
    if (!is_int_dtype(dt)) {
        const auto plain = mat.is_transposed() ? mat.transpose() : nullptr;
        const auto g = product_grid(plain ? *plain : mat);
        if (!g) return nullptr;
        limit = static_cast<int>(std::max<uint64_t>(1, g->blocks() / 4));
    }
    if (!mp->count_recipe_read(limit)) return nullptr;
    return pending_product_window(mat, {i}, j, 1);
}

std::unique_ptr<VectorBase> pending_product_diagonal(const MatrixBase& mat, int64_t offset) {
    const DataType dt = mat.get_data_type();
    if (!lazy_float(dt)) return nullptr;
    const auto pv = pending_product_view(mat);
    if (!pv) return nullptr;
    const uint64_t n = diagonal_length(mat.rows(), mat.cols(), offset);
    if (n == 0) return nullptr;
    const uint64_t r0 = offset < 0 ? static_cast<uint64_t>(-(offset + 1)) + 1 : 0;
    const uint64_t c0 = offset > 0 ? static_cast<uint64_t>(offset) : 0;
    // The factor goes on an operand as an O(1) view where that keeps its dtype (reordered_product's rule).
    auto scaled = [&](const std::shared_ptr<const MatrixBase>& x) -> std::shared_ptr<const MatrixBase> {
        const DataType d = x->get_data_type();
        const std::complex<double> f = pv->factor;
        if (f == std::complex<double>(1.0, 0.0)) return x;
        if (!lazy_float(d) || (f.imag() != 0.0 && !is_complex_dtype(d)) || (x->is_conjugated() && is_complex_dtype(d)))
            return nullptr;
        return std::shared_ptr<const MatrixBase>(x->scaled_clone(f));
    };
    const std::shared_ptr<const MatrixBase> plain_rt(pv->right->transpose());
    std::shared_ptr<const MatrixBase> l = scaled(pv->left), rt = plain_rt;
    if (!l) {
        l = pv->left;
        rt = scaled(plain_rt);
        if (!rt) return nullptr;
    }
    const uint64_t k = l->cols();
    uint64_t e = 0;
    visit_dtype(dt, [&](auto tag) { e = sizeof(typename decltype(tag)::type); });
    // Bands of operand rows a panel each (64 MB), 256 rows or more: the product of a band is scratch.
    const uint64_t band = std::max<uint64_t>(256, ooc::panel_rows(k * e));
    std::unique_ptr<MatrixBase> out;
    for (uint64_t b0 = 0; b0 < n; b0 += band) {
        const uint64_t b1 = std::min(n, b0 + band);
        auto prod = elementwise_multiply(*block::cut(*l, r0 + b0, r0 + b1, 0, k), *block::cut(*rt, c0 + b0, c0 + b1, 0, k));
        auto row = as_row_matrix(*reduce_axis(*prod, "sum", 1));
        if (row->get_data_type() != dt) row = convert(*row, dt, Keep::Dense);
        if (b0 == 0 && b1 == n) {
            out = std::move(row);
            break;
        }
        if (!out) out = ObjectFactory::create_matrix(1, n, dt, Structure::DENSE, "");
        ScatterValues values;
        values.matrix = row.get();
        const uint64_t zero = 0;
        if (!scatter_dense_run(*out, Positions(&zero, 1), b0, b1 - b0, values))
            throw std::logic_error("pending_product_diagonal: the result is not dense");
    }
    debug_trace::set_last("lazy.diagonal");
    return as_vector(std::move(out));
}

std::unique_ptr<MatrixBase> lazy_selection(const MatrixBase& a, StepAxis rows, StepAxis cols) {
    const DataType dt = a.get_data_type();
    const Structure st = a.get_structure();
    // Dense storage: stepped selections (a window is a view). Packed storage (571): windows (the
    // stored rows they reach, cpu::selection_gemv); a principal one is copied in its class first.
    const bool packed = st == Structure::TRIANGULAR || is_symmetric_family(st);
    const bool unit = rows.step == 1 && cols.step == 1;
    if ((st != Structure::DENSE && !packed) || (packed && (!unit || a.rows() != a.cols())) || !lazy_float(dt) ||
        cls::bit_view(a) || cls::closure(a) || (!packed && unit) || rows.step == 0 || cols.step == 0 ||
        a.get_scalar() != std::complex<double>(1.0, 0.0) || (a.is_conjugated() && is_complex_dtype(dt)) || !a.shared_mapper() || a.shared_mapper()->is_pending() ||
        std::min(rows.count, cols.count) < 16 || rows.count * cols.count < (uint64_t{1} << 16))
        return nullptr;
    auto recipe = std::make_shared<SelectionRecipe>();
    recipe->source = keep_operand(a);
    recipe->rows = rows;
    recipe->cols = cols;
    auto out = pending_result(std::move(recipe), Structure::DENSE, dt, rows.count, cols.count, false, "lazy selection",
                              [](const SelectionRecipe& r) {
                                  auto positions = [](const StepAxis& x) {
                                      std::vector<uint64_t> p(x.count);
                                      for (uint64_t q = 0; q < x.count; ++q)
                                          p[q] = static_cast<uint64_t>(static_cast<int64_t>(x.first) + static_cast<int64_t>(q) * x.step);
                                      return p;
                                  };
                                  const auto rp = positions(r.rows), cp = positions(r.cols);
                                  if (r.source->get_structure() != Structure::DENSE)
                                      return window_copy(*r.source, rp, r.cols.first, r.cols.count);
                                  return gather_dense(*r.source, rp, cp);
                              });
    debug_trace::set_last("lazy.selection");
    return out;
}

std::optional<SelectionView> pending_selection_view(const MatrixBase& m) {
    const auto mp = m.shared_mapper();
    if (!mp || !mp->is_pending() || m.is_subview() || m.get_scalar() != std::complex<double>(1.0, 0.0) ||
        (m.is_conjugated() && is_complex_dtype(m.get_data_type())))
        return std::nullopt;
    const auto r = std::dynamic_pointer_cast<const SelectionRecipe>(mp->recipe());
    if (!r) return std::nullopt;
    if (!m.is_transposed()) return SelectionView{r->source, r->rows, r->cols};
    return SelectionView{std::shared_ptr<const MatrixBase>(r->source->transpose()), r->cols, r->rows};
}

std::unique_ptr<VectorBase> scaled_vector_view(const VectorBase& v, std::complex<double> s) {
    const DataType dt = v.get_data_type();
    if (!lazy_float(dt) || (s.imag() != 0.0 && !is_complex_dtype(dt)) || (v.is_conjugated() && is_complex_dtype(dt)))
        return nullptr;
    auto c = v.clone();
    std::unique_ptr<VectorBase> out(static_cast<VectorBase*>(c.release()));
    out->set_scalar(out->get_scalar() * s);
    return out;
}

namespace {
// A @ B with a float or complex result, an operand with structural zeros, and an inf or nan
// among either operand's values: R1.md §8's rule (a structural zero times anything is 0, a stored
// value follows NumPy) for matrix products, as nonfinite_product for matrix-vector ones. The
// product of the operands with their non-finite entries 0 (every kernel agrees on finite
// input), then each output a non-finite term reaches gets those terms a(i, k) b(k, j) added,
// over the k where neither (i, k) of A nor (k, j) of B is structural (NumPy's product of the
// two values, complex ones by the plain formula). The finite rest is already in the output: a
// real non-finite sum absorbs it, and a complex one keeps it in a finite part (inf + 2j). The
// kernels differ: D @ v keeps the rule, while D @ X and X @ D (dense X), the bit kernels against
// a dense float operand, triangular and antisymmetric @ dense, the BLAS route of T @ T from
// n = 128 and every complex route read structural zeros as stored 0 (0 * inf = nan). The cost
// when it applies: one pass over each float operand (float64 kept with the storage,
// stored_magnitudes) and, per non-finite entry, one row or column of the other operand.
// W: double for a real result, std::complex<double> for a complex one. Null: not this case.
template <typename W>
std::unique_ptr<MatrixBase> nonfinite_matmul_t(const MatrixBase& a, const MatrixBase& b, const StructuralRule& ra,
                                               const StructuralRule& rb) {
    const uint64_t m = a.rows(), n = b.cols();
    using Entry = NonfiniteEntryT<W>;
    std::vector<Entry> bad_a, bad_b;
    // A real result: an operand's non-finite value is wrong only against the other's zeros that
    // a kernel does not multiply as stored (its structural zeros, or a bool's: the bit kernels
    // add its set entries only); against stored values every kernel gives NumPy's term. So an
    // operand is scanned first only where the other has such zeros, and the other one too once
    // the first has any (its entries are zeroed below, and a non-finite value of the other
    // against them is a term to add): T @ X of a packed float32 file and a finite dense X read T
    // twice past the memory, once for this scan (catalog 596). A complex term's value depends on
    // the kernel's formula (inf + 0j), so both are scanned there.
    auto meets_zeros = [](const MatrixBase& other, const StructuralRule& r) {
        return !rules::Rules<W>::is_real || r.kind != StructuralRule::None || other.get_data_type() == DataType::BIT;
    };
    const bool scan_a = meets_zeros(b, rb), scan_b = meets_zeros(a, ra);
    if ((scan_a && !nonfinite_entries(a, ra, bad_a)) || (scan_b && !nonfinite_entries(b, rb, bad_b))) return nullptr;
    if ((!scan_a && !bad_b.empty() && !nonfinite_entries(a, ra, bad_a)) || (!scan_b && !bad_a.empty() && !nonfinite_entries(b, rb, bad_b)))
        return nullptr;
    if (bad_a.empty() && bad_b.empty()) return nullptr;

    // A's non-finite entries by row (k, value); the rows of B they meet. B's non-finite entries
    // by row k (j, value); the columns of A they meet (k ascending).
    std::vector<std::vector<std::pair<uint64_t, W>>> a_by_row(m);
    std::unordered_map<uint64_t, std::vector<W>> b_rows;
    for (const Entry& e : bad_a) {
        a_by_row[e.i].push_back({e.j, e.v});
        if (b_rows.count(e.j)) continue;
        std::vector<W> row(n);
        read_rows(b, e.j, e.j + 1, row.data());
        b_rows.emplace(e.j, std::move(row));
    }
    std::map<uint64_t, std::vector<std::pair<uint64_t, W>>> b_by_row;
    for (const Entry& e : bad_b) b_by_row[e.i].push_back({e.j, e.v});
    std::vector<uint64_t> b_keys;
    std::vector<std::vector<W>> a_cols;
    if (!b_by_row.empty()) {
        const auto at = a.transpose();
        for (const auto& kv : b_by_row) {
            std::vector<W> col(m);
            read_rows(*at, kv.first, kv.first + 1, col.data());
            b_keys.push_back(kv.first);
            a_cols.push_back(std::move(col));
        }
    }

    auto zeroed = [](const MatrixBase& x, const std::vector<Entry>& bad) -> std::unique_ptr<MatrixBase> {
        if (bad.empty()) return nullptr;
        auto c = convert(x, x.get_data_type(), Keep::Structure);  // its values, factor 1
        for (const Entry& e : bad) set_value(*c, e.i, e.j, 0.0);
        return c;
    };
    const auto za = zeroed(a, bad_a), zb = zeroed(b, bad_b);
    auto out = matmul_now(za ? *za : a, zb ? *zb : b);
    if (out->get_scalar() != std::complex<double>(1.0, 0.0) || out->is_conjugated())
        out = convert(*out, out->get_data_type(), Keep::Structure);

    // Each output row's non-finite terms: A's entries (i, k) against B's row k; B's entries
    // (k, j) against a finite a(i, k) (a non-finite one is counted with A's).
    std::vector<std::vector<std::pair<uint64_t, W>>> patch(m);
    ParallelFor(0, m, [&](size_t i) {
        std::vector<W> acc;
        std::vector<char> hit;
        auto touch = [&](uint64_t j, W t) {
            if (acc.empty()) {
                acc.assign(n, W(0));
                hit.assign(n, 0);
            }
            acc[j] += t;
            hit[j] = 1;
        };
        for (const auto& [k, v] : a_by_row[i]) {
            const std::vector<W>& row = b_rows.at(k);
            for (uint64_t j = 0; j < n; ++j)
                if (!rb.at(k, j)) touch(j, scalar::multiply(v, row[j]));
        }
        for (size_t q = 0; q < b_keys.size(); ++q) {
            const uint64_t k = b_keys[q];
            const W av = a_cols[q][i];
            if (ra.at(i, k) || !rules::Rules<W>::isfinite(av)) continue;
            for (const auto& [j, v] : b_by_row.at(k)) touch(j, scalar::multiply(av, v));
        }
        for (uint64_t j = 0; j < hit.size(); ++j)
            if (hit[j]) patch[i].push_back({j, acc[j]});
    });
    for (uint64_t i = 0; i < m; ++i)
        for (const auto& [j, v] : patch[i]) set_value(*out, i, j, out->get_element_as_complex(i, j) + std::complex<double>(v));
    debug_trace::set_last("matmul.nonfinite");
    return out;
}

std::unique_ptr<MatrixBase> nonfinite_matmul(const MatrixBase& a, const MatrixBase& b) {
    const StructuralRule ra(a), rb(b);
    if (ra.kind == StructuralRule::None && rb.kind == StructuralRule::None) return nullptr;
    // A square identity is the scaling of the other operand (matmul_now's identity rule): exact
    // already. A rectangular one goes through the kernels, which read its zeros as stored (X @
    // identity([3, 5]) would have nan where X's inf met them).
    auto square_identity = [](const MatrixBase& m) {
        return m.get_structure() == Structure::IDENTITY && m.rows() == m.cols();
    };
    if (square_identity(a) || square_identity(b)) return nullptr;
    auto holds_nonfinite = [](DataType d) { return is_real_float_dtype(d) || is_complex_dtype(d); };
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (!holds_nonfinite(da) && !holds_nonfinite(db)) return nullptr;
    // (A window of a structured class: its structural positions are not its source's,
    // matrix_vector_multiply's limit too. A window of a dense matrix has none, and the other
    // operand's are still skipped: M[1:2, :] @ T would have nan where T's zeros met M's nan, as
    // M @ T and the copy do not). A pending product is not read here: that would compute it
    // before the reordered product.)
    if ((a.is_subview() && ra.kind != StructuralRule::None) || (b.is_subview() && rb.kind != StructuralRule::None) ||
        pending_product_view(a) || pending_product_view(b))
        return nullptr;
    if (a.rows() == 0 || a.cols() == 0 || b.cols() == 0) return nullptr;
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, da, db).result_dtype;
    if (is_complex_dtype(r)) return nonfinite_matmul_t<std::complex<double>>(a, b, ra, rb);
    if (is_real_float_dtype(r)) return nonfinite_matmul_t<double>(a, b, ra, rb);
    return nullptr;
}
}  // namespace


std::unique_ptr<MatrixBase> dispatch_matmul(const MatrixBase& a, const MatrixBase& b) {
    if (auto g = block::matmul(a, b)) return g;  // a grid: sums of leaf products (BlockOps.hpp)
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("Dimension mismatch");
    }
    // A zero block on either side: the zero of the product's dtype (pattern::zero_result).
    if (auto z = pattern::zero_result(promotion::BinaryOp::Matmul, a, b, a.rows(), b.cols())) return z;
    // A scaled rectangular identity: (s I) @ X = I @ (s X), each result element one term s x, so
    // the factor goes to the other operand and the identity keeps its structural zeros (the
    // guards below would write it out dense: (I[2, 3] * inf) @ X would have nan where X's inf met
    // its zeros, and a finite factor against a subnormal too). A square identity is the
    // product's scaling rule already.
    auto rect_identity = [](const MatrixBase& m) {
        return m.get_structure() == Structure::IDENTITY && m.rows() != m.cols() &&
               (m.get_scalar() != std::complex<double>(1.0, 0.0) || m.is_conjugated());
    };
    if (rect_identity(a) || rect_identity(b)) {
        // Only the part of the other operand that meets the identity's diagonal is in the result:
        // the rows (columns) past it are dropped, and for integers their values must not decide
        // the dtype or raise (uint64 [[2**62 + 3, 2**64 - 3]] @ (2 * identity((2, 1), int32))
        // would raise OverflowError for the dropped 2**64 - 3; so would a dropped -2**63 beside a
        // kept value past int64). That part times the square identity of the same factor.
        if (is_integer_or_bit(a.get_data_type()) && is_integer_or_bit(b.get_data_type()) &&
            (rect_identity(a) ? b : a).get_structure() != Structure::IDENTITY) {
            const bool left = rect_identity(a);
            const MatrixBase& id = left ? a : b;
            const MatrixBase& other = left ? b : a;
            const uint64_t k = std::min(id.rows(), id.cols());
            if (left ? other.rows() > k : other.cols() > k) {
                std::vector<uint64_t> rows(left ? k : other.rows());
                for (uint64_t i = 0; i < rows.size(); ++i) rows[i] = i;
                if (auto part = window_copy(other, rows, 0, left ? other.cols() : k)) {
                    auto sq = ObjectFactory::create_matrix(left ? id.rows() : k, left ? k : id.cols(), id.get_data_type(),
                                                           Structure::IDENTITY, "");
                    sq->set_scalar(id.get_scalar());
                    sq->set_conjugated(id.is_conjugated());
                    return left ? dispatch_matmul(*sq, *part) : dispatch_matmul(*part, *sq);
                }
            }
        }
        // uint64 with a signed integer has no matmul dtype: the product widens both operands from
        // their value bounds first (matmul_now), and the widened identity comes back here
        // ((2 * identity((2, 3), int16)) @ uint64 would raise the dtype rule's ValueError).
        if (uint64_with_signed(a.get_data_type(), b.get_data_type())) return matmul_now(a, b);
        // Two identities: s t (I @ J), the plain product (an identity, or the diagonal of k ones)
        // scaled once. Moving the factor to the other identity would make it a scaled rectangular
        // identity in turn, and the product would call itself until the stack ran out ((2 *
        // identity((3, 2))) @ identity((2, 4)) would crash the process).
        if (a.get_structure() == Structure::IDENTITY && b.get_structure() == Structure::IDENTITY) {
            // k >= min(m, n): an identity of the composed factor (matmul_now's identity rule).
            if (a.cols() >= std::min(a.rows(), b.cols())) return matmul_now(a, b);
            // Narrower: the first k diagonal places hold the composed factor, every other place is
            // a structural zero on both sides, so 0 whatever the factor (inf too).
            const auto pa = ObjectFactory::create_matrix(a.rows(), a.cols(), a.get_data_type(), Structure::IDENTITY, "");
            const auto pb = ObjectFactory::create_matrix(b.rows(), b.cols(), b.get_data_type(), Structure::IDENTITY, "");
            const auto prod = dispatch_matmul(*pa, *pb);
            if (is_integer_or_bit(prod->get_data_type()) && int_factors_compose_inexact(identity_factor(a), identity_factor(b)))
                return scalar_op(*scalar_op(*prod, ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(identity_factor(a).real()))),
                                 ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(identity_factor(b).real())));
            const std::complex<double> f = compose_factors(identity_factor(a), identity_factor(b));
            const ScalarArg arg = is_integer_or_bit(prod->get_data_type()) && scalar::is_exact_int_factor(f)
                                      ? ScalarArg::from_int64(static_cast<int64_t>(f.real()))
                                  : f.imag() == 0.0 ? ScalarArg::from_double(f.real()) : ScalarArg::from_complex(f);
            auto out = scalar_op(*prod, ScalarOpKind::Mul, arg);
            // Non-finite as the result reads it: a factor finite in double can be inf in the
            // result's dtype (1e40 in float32: (1e20 * identity((2, 3), float32)).T @ itself
            // would read nan off the diagonal). (0, 0) is a diagonal place (k >= 1).
            const std::complex<double> e0 = a.cols() > 0 && out->rows() > 0 && out->cols() > 0
                                                ? out->get_element_as_complex(0, 0) : std::complex<double>(0.0, 0.0);
            if (!std::isfinite(f.real()) || !std::isfinite(f.imag()) || !std::isfinite(e0.real()) || !std::isfinite(e0.imag())) {
                if (out->get_scalar() != std::complex<double>(1.0, 0.0) || out->is_conjugated())
                    out = convert(*out, out->get_data_type(), Keep::Structure);
                const uint64_t k = a.cols();
                for (uint64_t i = 0; i < out->rows(); ++i)
                    for (uint64_t j = 0; j < out->cols(); ++j)
                        if (i != j || i >= k) out->set_element_as_double(i, j, 0.0);
            }
            return out;
        }
        const MatrixBase& id = rect_identity(a) ? a : b;
        const MatrixBase& other = rect_identity(a) ? b : a;
        const std::complex<double> f = identity_factor(id);
        // The plain identity in the pair's own result dtype: scaling the other operand changes its
        // dtype (int64 * 2.0 is float64), and float64 with a float32 identity is float32, where
        // int64 with float32 is float64 (int64 @ (2 * identity((2, 3), float32)) must not be float32,
        // 2147483648 for 2147483650).
        const DataType pr = promotion::resolve(promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type()).result_dtype;
        auto plain = ObjectFactory::create_matrix(id.rows(), id.cols(), pr == DataType::BIT ? id.get_data_type() : pr,
                                                  Structure::IDENTITY, "");
        const ScalarArg arg = is_integer_or_bit(id.get_data_type()) && scalar::is_exact_int_factor(f)
                                  ? ScalarArg::from_int64(static_cast<int64_t>(f.real()))
                              : f.imag() == 0.0 ? ScalarArg::from_double(f.real()) : ScalarArg::from_complex(f);
        const auto scaled = identity_scaled_operand(other, arg, pr == DataType::BIT ? DataType::UNKNOWN : pr);
        return rect_identity(a) ? dispatch_matmul(*plain, *scaled)
                                : dispatch_matmul(*scaled, *plain);
    }
    {
        const DataType da = a.get_data_type(), db = b.get_data_type();
        auto single = [](DataType d) { return d == DataType::FLOAT32 || d == DataType::COMPLEX64; };
        auto dbl = [](DataType d) { return d == DataType::FLOAT64 || d == DataType::COMPLEX128; };
        if ((single(da) && dbl(db)) || (dbl(da) && single(db))) {
            const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, da, db).result_dtype;
            const auto wa = single_operand(a, r), wb = single_operand(b, r);
            if (wa || wb) return dispatch_matmul(wa ? *wa : a, wb ? *wb : b);
        }
    }
    // A non-finite factor (M * inf, M * nan) is not carried through the product: s (A @ B) is
    // inf where NumPy's product of the logical values has 0 * inf = nan. Such an operand is
    // written out (its logical values) first, as dense_gemv_rule does for matrix-vector.
    {
        auto finite = [](std::complex<double> s) { return std::isfinite(s.real()) && std::isfinite(s.imag()); };
        const bool fa = finite(a.get_scalar()), fb = finite(b.get_scalar());
        // Two double-precision identities the identity rule takes keep their class: the rule's
        // composed factor is NumPy's diagonal product (inf, 0 or a subnormal there too), and the
        // zeros stay structural, as the diagonal this branch would write (matrix_power(2.0**600 *
        // I, k) stays diagonal). Real only: complex infinities are not R1 (R1.md §8).
        auto real_identity = [](const MatrixBase& m) {
            return m.get_structure() == Structure::IDENTITY && m.get_data_type() == DataType::FLOAT64;
        };
        auto wide_identity = [&real_identity](const MatrixBase& m) {
            return real_identity(m) ||
                   (m.get_structure() == Structure::IDENTITY && m.get_data_type() == DataType::COMPLEX128);
        };
        const bool square_rule = a.cols() >= std::min(a.rows(), b.cols());
        const bool identity_rule = wide_identity(a) && wide_identity(b) && square_rule;
        if ((!fa || !fb) && !(real_identity(a) && real_identity(b) && square_rule)) {
            // With its class: written out dense, a diagonal's or triangle's structural zeros
            // become stored ones, so (inf * D) @ (inf * D) and matrix_power(inf * T, k) would have
            // nan where they are 0, and a dense class.
            // (An identity keeps its factor through the conversion: a square real one becomes the
            // diagonal of its value, anything else dense.)
            auto written = [&finite](const MatrixBase& m) -> std::unique_ptr<MatrixBase> {
                if (m.get_structure() != Structure::IDENTITY) {
                    auto w = convert(m, m.get_data_type(), Keep::Structure);
                    return finite(w->get_scalar()) ? std::move(w) : write_out(m);  // (never the same view again)
                }
                if (m.rows() != m.cols() || is_complex_dtype(m.get_data_type())) return write_out(m);
                auto d = ObjectFactory::create_matrix(m.rows(), m.cols(), m.get_data_type(), Structure::DIAGONAL, "");
                const double val = m.rows() > 0 ? m.get_element_as_double(0, 0) : 0.0;
                for (uint64_t i = 0; i < m.rows(); ++i) d->set_element_as_double(i, i, val);
                return d;
            };
            const std::unique_ptr<MatrixBase> wa = fa ? nullptr : written(a);
            const std::unique_ptr<MatrixBase> wb = fb ? nullptr : written(b);
            return dispatch_matmul(wa ? *wa : a, wb ? *wb : b);
        }
        if (!identity_rule && composed_factor_leaves_range(a.get_scalar(), b.get_scalar()))
            return dispatch_matmul(*write_out(a), *write_out(b));
        // A view whose factor takes its stored values out of range (0 * M of 1e300: (0 * M) @
        // (0 * M) would be nan, the values' product 0): its values, class kept.
        // (Not for a pending product: its factor goes to the reordered product's vector side.
        // Nor for the identity rule's pair: its product is the composed factor, no sum.)
        if (!identity_rule && !pending_product_view(a) && !pending_product_view(b)) {
            // Or a factor carried through a product of stored values that leaves the range on its
            // own (1e-300 * M of 1e300 times B of 1e10: M B is inf, the values' product 1e10).
            auto carried = [](const MatrixBase& m) {
                const std::complex<double> f = m.get_scalar();
                return f != std::complex<double>(1.0, 0.0) && f != std::complex<double>(-1.0, 0.0);
            };
            bool la = view_leaves_range(a), lb = view_leaves_range(b);
            // An integer or bool operand's magnitudes from its value range (its least nonzero
            // value is at least 1): int32 [[2]] @ (0.5 * [[1e308]]) is not inf, the values'
            // product is 1e308.
            auto mags = [](const MatrixBase& m) -> std::optional<StoredMagnitudes> {
                if (auto r = stored_magnitudes(m, true)) return r;
                const auto ir = int_range(m);
                if (!ir) return std::nullopt;
                StoredMagnitudes out;
                const int128 big = std::max(ir->hi, -ir->lo);
                out.hi = static_cast<double>(big);
                out.lo = big > 0 ? 1.0 : std::numeric_limits<double>::infinity();
                return out;
            };
            if (!la && !lb && (carried(a) || carried(b))) {
                const auto sa = mags(a), sb = mags(b);
                if (sa && sb && sa->hi > 0 && sb->hi > 0 &&
                    (sa->hi * sb->hi * static_cast<double>(std::max<uint64_t>(a.cols(), 1)) >
                         std::numeric_limits<double>::max() / 4 ||
                     sa->lo * sb->lo < std::numeric_limits<double>::min()))
                    la = carried(a), lb = carried(b);
            }
            // (Not an identity: converted with its class it is the same scaled identity, and the
            // product would call itself until the stack ran out: (2 * identity((3, 2))) @
            // identity((2, 4)). Its products are matmul_now's identity rules.)
            la = la && a.get_structure() != Structure::IDENTITY;
            lb = lb && b.get_structure() != Structure::IDENTITY;
            if (la || lb) {
                const std::unique_ptr<MatrixBase> wa = la ? convert(a, a.get_data_type(), Keep::Structure) : nullptr;
                const std::unique_ptr<MatrixBase> wb = lb ? convert(b, b.get_data_type(), Keep::Structure) : nullptr;
                return dispatch_matmul(wa ? *wa : a, wb ? *wb : b);
            }
        }
        // A half / single view's values are rounded products: its own values, not the factor
        // carried to the product (as for the matrix-vector rule).
        // (Not a square identity: its product is the scaling rule, the other operand times the
        // identity's rounded value; written out, its zeros would meet inf as stored ones.)
        // (Nor a rectangular identity: converted with its class it is the same view again; the
        // rounded value is read where it is written out.)
        const bool ra = view_rounds_values(a) && a.get_structure() != Structure::IDENTITY,
                   rb = view_rounds_values(b) && b.get_structure() != Structure::IDENTITY;
        if (ra || rb) {
            // Its class kept (a scaled triangle's product stays triangular).
            const std::unique_ptr<MatrixBase> wa = ra ? convert(a, a.get_data_type(), Keep::Structure) : nullptr;
            const std::unique_ptr<MatrixBase> wb = rb ? convert(b, b.get_data_type(), Keep::Structure) : nullptr;
            return dispatch_matmul(wa ? *wa : a, wb ? *wb : b);
        }
    }
    if (auto out = closure_block_product(a, b)) return out;
    if (auto out = nonfinite_matmul(a, b)) return out;
    if (auto out = reordered_product(a, b)) return out;
    if (auto out = lazy_product(a, b)) return out;
    return matmul_now(a, b);
}

// R4c's loop: rows [i0, i1) of the dense result `out` (n columns) from rows of X read as W
// (`x`, xc wide) and the diagonal d. Each operand value is rounded to the kernel dtype c, as
// R5's operands are DenseMatrix<c> (float32 / complex64 for the half dtypes); one product
// (exact in double for real c), rounded to c, then to E. Integers exact: false when a product
// leaves [lo, hi]. A function template, not a lambda nested in a generic one (MSVC).
// Each operand value rounded to the kernel dtype c (float32 / complex64; other dtypes keep it).
static int64_t diag_round_to(int64_t v, DataType) { return v; }
static double diag_round_to(double v, DataType c) {
    return c == DataType::FLOAT32 ? static_cast<double>(static_cast<float>(v)) : v;
}
static std::complex<double> diag_round_to(std::complex<double> v, DataType c) {
    return c == DataType::COMPLEX64 ? std::complex<double>(std::complex<float>(v)) : v;
}

// One product f * t of the diagonal kernels, stored as E in `out`. Integers (W int64): formed in
// 128 bits (uint64 operands zero-extended), false when it leaves [lo, hi]. Floats and complex: the
// product rounded to c, then Rules<E>::from_complex.
struct DiagBounds {
    bool u64;
    int128 lo, hi;
};
template <typename E>
static bool diag_product(int64_t f, int64_t t, DataType, const DiagBounds& b, E& out) {
    int128 v;
    const bool wide = b.u64 ? mul_overflow(static_cast<int128>(static_cast<uint64_t>(f)),
                                           static_cast<int128>(static_cast<uint64_t>(t)), &v)
                            : mul_overflow(static_cast<int128>(f), static_cast<int128>(t), &v);
    if (wide || v < b.lo || v > b.hi) return false;
    out = diag_elem_from_int<E>(v);
    return true;
}
template <typename E, typename W>
static bool diag_product(W f, W t, DataType c, const DiagBounds&, E& out) {
    out = rules::Rules<E>::from_complex(std::complex<double>(diag_round_to(f * t, c)));
    return true;
}

template <typename W, typename E>
static bool diag_dense_fill(const W* x, uint64_t xc, const W* d, bool left, uint64_t i0, uint64_t i1,
                            uint64_t cols_out, DataType c, const DiagBounds& b, E* out, uint64_t n) {
    for (uint64_t i = i0; i < i1; ++i) {
        const W* xr = x + (i - i0) * xc;
        E* z = out + (i - i0) * n;
        for (uint64_t j = 0; j < cols_out; ++j)
            if (!diag_product(left ? d[i] : d[j], diag_round_to(xr[j], c), c, b, z[j])) return false;
        std::fill(z + cols_out, z + n, E(0));
    }
    return true;
}

template <typename W, typename E>
static bool diag_dense_blocks(const MatrixBase& D, const MatrixBase& X, bool left, DataType r, DataType c, MatrixBase& res) {
    const uint64_t m = res.rows(), n = res.cols();
    const uint64_t nd = std::min(D.rows(), D.cols());
    const uint64_t xc = X.cols();
    const uint64_t rows_out = left ? std::min(m, nd) : m;  // the rows of X read
    const uint64_t cols_out = left ? n : std::min(nd, n);  // the columns written
    std::vector<W> d(nd);
    read_diagonal(D, d.data());
    for (auto& v : d) v = diag_round_to(v, c);
    const IntRange lim = dtype_range(r);
    const DiagBounds bounds{r == DataType::UINT64, lim.lo, lim.hi};  // ({0, 0} when r is no integer dtype)
    const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 18) / std::max<uint64_t>(xc, 1));
    std::vector<W> rows(std::min(block, rows_out) * xc);
    const W* x = rows.data();
    const W* dp = d.data();
    io::Stored out(res, /*whole=*/true);
    auto w = out.rows<E>();
    for (uint64_t i0 = 0; i0 < rows_out; i0 += block) {
        const uint64_t i1 = std::min(rows_out, i0 + block);
        read_rows(X, i0, i1, rows.data());
        std::atomic<bool> overflow{false};
        ParallelForRange(i0, i1, [&](size_t r0, size_t r1) {
            E* const z = w.span(r0, (r1 - r0) * n);
            if (!diag_dense_fill<W, E>(x + (r0 - i0) * xc, xc, dp, left, r0, r1, cols_out, c, bounds, z, n))
                overflow.store(true, std::memory_order_relaxed);
            w.put_span(z, r0, (r1 - r0) * n);
        }, 16);
        if (overflow.load()) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
    }
    ParallelForRange(rows_out, m, [&](size_t r0, size_t r1) {  // (a rectangular diagonal's rows of zeros)
        E* const z = w.span(r0, (r1 - r0) * n);
        std::fill_n(z, (r1 - r0) * n, E(0));
        w.put_span(z, r0, (r1 - r0) * n);
    }, 16);
    out.finish();
    return true;
}

template <typename W>
static bool diag_dense_product(const MatrixBase& D, const MatrixBase& X, bool left, DataType r, MatrixBase& res) {
    const DataType c = promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    bool ok = false;
    visit_dtype(res.get_data_type(), [&](auto tag) {
        using E = typename decltype(tag)::type;
        if constexpr (!rules::Rules<E>::is_bool) ok = diag_dense_blocks<W, E>(D, X, left, r, c, res);
    });
    return ok;
}

// Matrix product. One normaliser in front of a few kernels with declared contracts
// (cpu::matmul). The result dtype is the resolver's. Rules:
//   R1 identity:   I @ X and X @ I are scalar operations on X.
//   R2 bit-packed: bit @ bit counts paths (int32; strictly upper x strictly upper stays
//                  triangular); bit @ dense float64/float32/int32/int16 keeps the bit operand packed.
//   R3 triangular: upper @ upper stays upper triangular (every real dtype and complex64 /
//                  complex128).
//   R4 diagonal:   diag @ diag stays diagonal (O(n)); diag @ triangular stays triangular (R4b);
//                  diag (or a rectangular identity) @ anything else scales rows / columns (R4c).
//   R5 dense:      everything else; operands become DenseMatrix<c> (c = r, or float32 /
//                  complex64 for the float16 dtypes, which have no arithmetic) and the result
//                  is cast to r.
// Structured rules skip structural zeros, so they differ from NumPy only where a skipped
// 0 * inf or 0 * nan would have produced nan.
static std::unique_ptr<MatrixBase> product_now(const MatrixBase& a, const MatrixBase& b);
//   The class: a dense product is stored as the class the product's algebra gives it
//   (structure::resolve_product_structure: X @ X.T symmetric, X @ X.H Hermitian, S @ S symmetric);
//   R5 writes it packed (packed_product), the integer products are packed here.
static std::unique_ptr<MatrixBase> matmul_now(const MatrixBase& a, const MatrixBase& b) {
    auto out = product_now(a, b);
    if (out->get_structure() != Structure::DENSE) return out;
    const auto rs = structure::resolve_product_structure(a, b, out->get_data_type());
    return rs.structure == Structure::DENSE ? std::move(out) : pack_as(*out, rs.structure, false);
}

// The plan of a panel product (cpu::int_panel_route, cpu::panel_route): its one route, the panel
// buffers' working memory beside a result of `elems` elements of `t` (written into once).
static core::Cost panel_cost(const core::Route& route, uint64_t elems, DataType t) {
    uint64_t e = 0;
    visit_dtype(t, [&](auto tag) { e = sizeof(typename decltype(tag)::type); });
    core::Cost cost;
    cost.op = "matmul";
    cost.result_bytes = elems * e;
    cost.routes[0] = route;
    cost.routes[0].temp_bytes = ooc::kPanelBytes;
    return cost;
}

// The integer panels' working memory under the plan: its claim on the route (less the result's part
// when the claim holds the result too), or the route's want when a caller's claim or no limit
// covers it.
static uint64_t panel_work(const core::Plan& plan) { return std::min(plan.working(), plan.route().work_want); }

// R5i integer products (integer or bool operands, not bool @ bool: the popcount kernels), in the
// dtype the value bounds give: exact float GEMM panels through the shared reader
// (cpu::int_product_panels), every class and view read a panel at a time, nothing written out
// whole. Identities and diagonals keep their O(n^2) rules, two triangles the triangle kernel
// (a third of the work). Null: not this case, or values too large for an exact panel (the exact
// kernels below decide).
static std::unique_ptr<MatrixBase> int_panel_product(const MatrixBase& a, const MatrixBase& b, DataType r) {
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (!is_int_dtype(r) || !is_integer_or_bit(da) || !is_integer_or_bit(db) || (da == DataType::BIT && db == DataType::BIT)) return nullptr;
    const Structure sa = a.get_structure(), sb = b.get_structure();
    auto scaling = [](Structure s) { return s == Structure::IDENTITY || s == Structure::DIAGONAL; };
    if (scaling(sa) || scaling(sb) || (sa == Structure::TRIANGULAR && sb == Structure::TRIANGULAR)) return nullptr;
    if (a.rows() == 0 || a.cols() == 0 || b.cols() == 0 || cls::closure(a) || cls::closure(b)) return nullptr;
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return nullptr;
    const DataType target = product_int_dtype(*ra, *rb, a.cols(), r);
    const IntRange sum = range_scale(range_mul(*ra, *rb), a.cols());
    // Every partial sum lies between 0 and the bound of the whole sum: the target holds it.
    if (!is_int_dtype(target) || !bounded_int_dtype(IntRange{std::min<int128>(sum.lo, 0), std::max<int128>(sum.hi, 0)}, target))
        return nullptr;
    auto mag = [](const IntRange& x) { return std::max<int128>(x.hi, -x.lo); };
    const auto route = cpu::int_panel_route(a, b, mag(*ra), mag(*rb));
    if (!route) return nullptr;
    // The plan before the result: the panels are its working memory (catalog 695: four 64 MB
    // buffers taken whatever the room, a 300 MB cgroup's int32 product at n = 6000 killed).
    const core::Plan plan = entry_plan({&a, &b}, panel_cost(*route, a.rows() * b.cols(), target));
    auto out = ObjectFactory::create_matrix(a.rows(), b.cols(), target, Structure::DENSE);
    if (!cpu::int_product_panels(a, b, *out, mag(*ra), mag(*rb), panel_work(plan))) return nullptr;
    return out;
}

// The plan of a dense product (R5; core/MemoryPlan.hpp, §3.4.4). The RAM route runs the BLAS
// product on the operands' storage: its working memory is the operands' files and the copies
// written out for it (nothing for storage already in RAM); past the room it still runs, each row
// panel of C reading B again. The tiled route (float and complex, a product of more than one
// panel) holds a strip of one operand while the other one's strips stream past it: at least
// three strips of the grid's larger block side, wanted all of the operands and two 64 MB panels; B is read once per held strip. Both give the same bits (ooc/TiledGemm.hpp), so the
// plan picks only how often the files are read. The temporaries: the written-out operands
// (twice), a cast of the result and 64 MB.
// The class R5 stores a dense product as (matmul_now): the symmetric or Hermitian class its
// algebra gives it (X @ X.T, X @ X.H, S @ S), written packed by the kernel, for the BLAS dtypes.
static Structure packed_product(const MatrixBase& a, const MatrixBase& b, DataType c) {
    if (!is_blas_dtype(c)) return Structure::DENSE;
    const Structure s = structure::resolve_product_structure(a, b, c).structure;
    return s == Structure::SYMMETRIC || s == Structure::HERMITIAN ? s : Structure::DENSE;
}

static core::Cost matmul_cost(const MatrixBase& a, const MatrixBase& b, DataType c, DataType r) {
    const uint64_t m = a.rows(), k = a.cols(), n = b.cols();
    uint64_t e = 0;  // the BLAS element's bytes (0: no tiled route)
    visit_dtype(c, [&](auto tag) {
        if constexpr (rules::is_blas_v<typename decltype(tag)::type>) e = sizeof(typename decltype(tag)::type);
    });
    const uint64_t ce = e ? e : 16;
    // The operands the kernel reads in place are the cost's operands (their residency and their
    // sweeps the plan's); the others are written out first, a copy in the RAM route's work.
    uint64_t want = 0, copies = 0, a_file = 0, files = 0;  // (a_file: A's bytes read from its file)
    core::Cost cost;
    bool stored_a = false, stored_b = false;
    for (const MatrixBase* x : {&a, &b}) {
        const auto mp = x->shared_mapper();
        const bool stored = mp && !mp->is_pending() && mm_dense_ready(*x, c);
        (x == &a ? stored_a : stored_b) = stored;
        if (!stored) {
            copies += x->rows() * x->cols() * ce;
            want += x->rows() * x->cols() * ce;
            continue;
        }
        // (A window is read at its base's stride: about its own rows' bytes.)
        const uint64_t bytes = x->is_subview() ? x->rows() * x->cols() * ce : mp->get_data_size();
        if (x == &a && x->is_file_backed()) a_file = bytes;
        files += bytes;  // (the stored operands: the tiled route wants them held; in RAM they cost the plan nothing)
        if (x == &b && b.shared_mapper() == a.shared_mapper() && stored_a) continue;  // (one storage: A @ A.T)
        cost.add_operand(mp.get(), bytes);
    }
    // A A^T or A^T A of one storage (gemm_watched's ?syrk case: the same window of it).
    const bool gram = copies == 0 && a.shared_mapper() && a.shared_mapper() == b.shared_mapper() &&
                      a.is_transposed() != b.is_transposed() && !a.is_conjugated() && !b.is_conjugated() &&
                      a.row_offset() == b.row_offset() && a.col_offset() == b.col_offset() && a.rows() == b.cols();
    const uint64_t rows = std::max<uint64_t>(m, 1);
    const ooc::GemmGrid grid = ooc::gemm_grid(static_cast<blas_int>(rows), static_cast<blas_int>(n), static_cast<blas_int>(k),
                                              is_complex_dtype(c), gram, ce);
    const uint64_t step = static_cast<uint64_t>(grid.rows);
    // Reads of the operands that do not stay in memory: A once, B once per strip of C's rows.
    const double ab = double(std::max<uint64_t>(m * k + k * n, 1));
    auto passes = [=](uint64_t strips) { return (double(m * k) + double(k * n) * double(strips)) / ab; };
    cost.op = "matmul";
    // (A packed result: its upper triangle.)
    cost.result_bytes = (packed_product(a, b, c) == Structure::DENSE ? m * n : m * (m + 1) / 2) * ce;
    uint64_t temps = 2 * copies + (c != r ? m * n * 16 : 0) + ooc::kPanelBytes;
    if (is_int_dtype(c)) {  // (the dense kernel's digits past one exact dgemm: their bounds, or the dtype's)
        const auto ra = int_range(a), rb = int_range(b);
        auto mag = [](const std::optional<IntRange>& x) { return x ? std::max<int128>(x->hi, -x->lo) : int128(1) << 64; };
        temps += cpu::int_split_storage_bytes(m, k, n, mag(ra), mag(rb));
    }
    const uint64_t ram_strips = (rows + step - 1) / step;
    cost.routes[0] = core::Route{"ram.gemm", 0, want, temps, a_file || want ? passes(ram_strips) : 1.0};
    cost.n_routes = 1;
    // Past the memory A is read once and B once per strip of C's rows (the RAM route's strips, or
    // the tiled route's held strips at its work); one storage for both (A @ A.T): B's.
    const int ia = stored_a ? 0 : -1, nops = cost.n_operands;
    const int ib = !stored_b ? -1 : b.shared_mapper() == a.shared_mapper() && stored_a ? ia : (stored_a ? 1 : 0);
    auto sweeps = [ia, ib, nops](uint64_t strips) {
        return [ia, ib, nops, strips](int i, uint64_t) {
            if (i >= nops) return core::Sweeps{0, 1};
            return core::Sweeps{i == ib ? double(strips) : i == ia ? 1.0 : 0.0, 0};
        };
    };
    cost.routes[0].sweeps = sweeps(ram_strips);
    // (the counter's formula, blas::cost: a Gram product's ?syrk half the ?gemm's)
    const double mnk = gram ? blas::cost::syrk(int64_t(m), int64_t(k)) : blas::cost::gemm(int64_t(m), int64_t(n), int64_t(k));
    cost.routes[0].arithmetic = [mnk](uint64_t) { return mnk; };
    // (A thin product is the panel product on every route: one read of A, no tiled route.)
    const bool thin = m > 1 && n <= static_cast<uint64_t>(ooc::kThinColumns) && k >= 2;
    if (thin) cost.routes[0].passes = 1.0, cost.routes[0].sweeps = sweeps(1);
    // A thin product of a file, as A @ v's (matvec_cost): the RAM route while its operands fit
    // (its minimum), else the panel product's streaming route, two panels of working memory. The
    // RAM route past the room claimed what was left and no walk had room for its read buffers, so
    // the file was read in the mapping, fault by fault (A @ X of 4 columns, a 14.8 GB float64 file
    // on 15 GB: 12.6 s, A @ v 6.0).
    if (thin && a_file) {
        // (Its operands' pages are the RAM route's work, not kept beside it: undeclared.)
        cost.n_operands = 0;
        cost.routes[0].work_min = cost.routes[0].work_want = want + files;
        cost.routes[0].sweeps = nullptr;
        cost.routes[1] = core::Route{"ooc.panel_product", 0, 2 * ooc::kPanelBytes, temps, 1.0};
        cost.routes[1].arithmetic = cost.routes[0].arithmetic;
        cost.n_routes = 2;
    }
    if (e && want + files && step < m && k >= 2 && !thin) {
        cost.routes[1] = core::Route{"ooc.tiled_gemm", ooc::tiled_gemm_min(k, e, grid), want + files + 2 * ooc::kPanelBytes, temps, 1.0};
        // (B is read once per held strip of the work the plan grants.)
        cost.routes[1].passes_at = [=](uint64_t work) {
            const uint64_t held = static_cast<uint64_t>(ooc::tiled_strips(static_cast<blas_int>(m), static_cast<blas_int>(n), k * e,
                                                                          grid.rows, grid.cols, work, true).held);
            return passes((m + held - 1) / held);
        };
        cost.routes[1].sweeps = [=](int i, uint64_t work) {
            const uint64_t held = static_cast<uint64_t>(ooc::tiled_strips(static_cast<blas_int>(m), static_cast<blas_int>(n), k * e,
                                                                          grid.rows, grid.cols, work, true).held);
            return sweeps((m + held - 1) / held)(i, work);
        };
        cost.routes[1].arithmetic = cost.routes[0].arithmetic;
        cost.n_routes = 2;
    }
    return cost;
}

// The tiled route's working memory in bytes, 0 for the RAM route (cpu::matmul's `tiled`). A nested
// plan whose caller's claim covers the route has no claim of its own: the route's want.
static uint64_t tiled_work(const core::Plan& plan) {
    const core::Route& route = plan.route();
    return std::strcmp(route.name, "ooc.tiled_gemm") == 0 ? (plan.claimed() ? plan.claimed() : route.work_want) : 0;
}

static std::unique_ptr<MatrixBase> product_now(const MatrixBase& a, const MatrixBase& b) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("Dimension mismatch");
    }
    // The call's destination is its result's alone (the dense kernel's): no operand copy or
    // other step on the way writes into it. A fresh one (a save's section) stays open: every
    // route's result is new storage of its class, written there (operand copies set it aside).
    core::Destination::Aside dest(core::Destination::Aside::Keep::Fresh);
    const DataType da = a.get_data_type(), db = b.get_data_type();
    if (uint64_with_signed(da, db)) {
        // uint64 with a signed integer (see bounded_elementwise): int64 when the bound fits it, else uint64 when the
        // bound is non-negative, else int64, where the exact accumulation raises past 64 bits.
        // Only when both operands' values fit the chosen type (a conversion must not wrap them);
        // otherwise the TypeError below (NumPy computes in float64).
        // A square identity with an exact integer factor first: f X element by element, each
        // element one term, exact as `*` is (DType System §7; (-1 * identity(2, int8)) @ uint64
        // [2**63, 1] must not raise though [-2**63, -1] fits int64).
        for (const bool left : {true, false}) {
            const MatrixBase& id = left ? a : b;
            const MatrixBase& x = left ? b : a;
            if (id.get_structure() != Structure::IDENTITY || id.rows() != id.cols() || id.is_subview()) continue;
            const std::complex<double> f = identity_factor(id);
            if (!scalar::is_exact_int_factor(f)) continue;
            auto r = scalar_op(x, ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(f.real())));
            // The dtype the rule below gives a dense operand (int64 when it holds both operands
            // and the bound, else uint64 when the bound is non-negative), where it holds the
            // result: f X alone keeps X's dtype, so identity(uint64) @ int8 X would be int8 (narrower
            // than NumPy's float64) and identity(int8) @ uint64 X uint64 (a dense eye is int64).
            const auto ia = int_range(a), ib = int_range(b);
            if (ia && ib) {
                const IntRange bound = range_scale(range_mul(*ia, *ib), a.cols());
                const DataType t = uint64_with_signed_dtype(*ia, *ib, bound);
                const auto rr = int_range(*r);
                if (t != DataType::UNKNOWN && t != r->get_data_type() && rr && bounded_int_dtype(*rr, t)) return widen(*r, t);
            }
            return r;
        }
        const auto ra = int_range(a), rb = int_range(b);
        if (ra && rb) {
            // An empty inner dimension sums no terms: the bound is [0, 0] (an empty operand
            // must not raise the dtype rule's ValueError, where the same dtypes with values work).
            const IntRange sum = a.cols() > 0 ? range_scale(range_mul(*ra, *rb), a.cols()) : IntRange{0, 0};
            // The uint64 rule (a uint64 operand from 2**63 times a signed operand of zeros has the
            // bound [0, 0], which alone would choose int64, and int64 does not hold 2**63); where
            // no 64-bit type holds it all, int64, whose exact accumulation raises past 64 bits.
            const DataType u = uint64_with_signed_dtype(*ra, *rb, sum);
            const DataType t = u == DataType::UNKNOWN ? promotion::resolve_exact(promotion::BinaryOp::Matmul, da, db) : u;
            auto fits = [&](const IntRange& x) { return bounded_int_dtype(x, t).has_value(); };
            if (fits(*ra) && fits(*rb)) return dispatch_matmul(*widen(a, t), *widen(b, t));
            // uint64 values of 2^63 or more with a signed operand: the uint64 rule (R1.md §8: uint64
            // computes in int64; such values raise OverflowError, not the dtype rule's ValueError
            // "no integer dtype holds both").
            throw std::overflow_error(
                "matmul: a uint64 operand with values of 2**63 or more and a signed integer operand with "
                "negative values: no integer type holds both; convert one operand first (e.g. to float64)");
        }
    }
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, da, db).result_dtype;
    if (auto w = int_panel_product(a, b, r)) return w;
    if (auto w = bounded_matmul(a, b, r)) return w;
    const Structure sa = a.get_structure(), sb = b.get_structure();
    const uint64_t m = a.rows(), n = b.cols();

    // R1 identity.
    // I(m, k) @ I(k, n) is I(m, n) only when k >= min(m, n); with a narrower k the product has
    // k ones (IdentityMatrix(3, 2) @ IdentityMatrix(2, 3) is diag(1, 1, 0)).
    if (sa == Structure::IDENTITY && sb == Structure::IDENTITY && a.cols() >= std::min(m, n)) {
        // An identity entry's value is conj?(1 * s) (math/ViewValue.hpp).
        // Integers by the value bounds, as every integer product ((2^40 I) @ (2^40 I)
        // of int64 must not be an int64 identity of factor 2^80, read as INT64_MIN; the diagonal and
        // dense products raise).
        DataType rt = r;
        if (is_integer_or_bit(r) && r != DataType::BIT) {
            const auto ra = int_range(a), rb = int_range(b);
            if (ra && rb) {
                const auto t = bounded_int_dtype(range_mul(*ra, *rb), r);
                if (!t) throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                rt = *t;
            }
        }
        // Each factor as its elements read (a scaled float16 / float32 / complex64 identity rounds
        // it to its dtype): identity(int32) @ (0.1 * identity(float16)) must not read 0.1
        // where the operand holds 0.0999755859375.
        const std::complex<double> fa = identity_factor(a), fb = identity_factor(b);
        if (is_integer_or_bit(r) && int_factors_compose_inexact(fa, fb)) {
            const auto plain = ObjectFactory::create_matrix(m, n, r, Structure::IDENTITY, "");
            return scalar_op(*scalar_op(*plain, ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(fa.real()))),
                             ScalarOpKind::Mul, ScalarArg::from_int64(static_cast<int64_t>(fb.real())));
        }
        auto res = ObjectFactory::create_matrix(m, n, rt, Structure::IDENTITY);
        res->set_scalar(compose_factors(fa, fb));
        return res;
    }
    auto identity_times = [&](const MatrixBase& id, const MatrixBase& other) {
        // The identity's element as it reads (a scaled single-precision view rounds its value to
        // its dtype: (1/3) I of float32 is 0.3333333432674408 everywhere else, and an int32
        // [3, 3] @ it must not give 1.0 where the export gives 1.0000000298023224).
        const std::complex<double> s = id.rows() > 0 ? id.get_element_as_complex(0, 0)
                                                     : view_value(1.0, id.get_scalar(), id.is_conjugated());
        // An integer result multiplies by an exact integer: a Python float 1.0 would promote int64 /
        // uint64 to float64 and back, rounding above 2^53.
        const bool int_factor = is_integer_or_bit(r) && scalar::is_exact_int_factor(s);
        const ScalarArg arg = int_factor ? ScalarArg::from_int64(static_cast<int64_t>(s.real()))
                            : s.imag() == 0.0 ? ScalarArg::from_double(s.real()) : ScalarArg::from_complex(s);
        return identity_scaled_operand(other, arg, r);  // integer-safe, promotes
    };
    if (sa == Structure::IDENTITY && a.rows() == a.cols()) return identity_times(a, b);
    if (sb == Structure::IDENTITY && b.rows() == b.cols()) return identity_times(b, a);

    // A route's plan before it places its result: a and b read, the result (`dt`, class `st`)
    // placed by it, `work` the route's scratch (matmul's routes below; the rest still place with
    // none: the KNOWN "matrix product" breach, tests/atlas/io_column.py).
    auto route_plan = [&](DataType dt, Structure st, uint64_t work = 0) {
        const MatrixBase* in[] = {&a, &b};
        return entry_plan("matmul", in, result_bytes_of(m, n, dt, st), true, work);
    };

    // R2 bit-packed.
    const auto bit_ready = mm_bit_ready;
    if (r == DataType::INT32 && bit_ready(a) && bit_ready(b)) {
        if (mm_path_count_pair(a, b)) {  // the path-count kernel: strict operands
            const core::Plan plan = route_plan(path_count_dtype(m), Structure::TRIANGULAR);
            auto res = mm_make_triangular(path_count_dtype(m), m, false);
            cpu::matmul(a, b, *res);
            return res;
        }
        const core::Plan plan = route_plan(r, Structure::DENSE);
        auto res = std::make_unique<DenseMatrix<int32_t>>(m, n);
        // M M^T / M^T M of one stored bit matrix (C @ C.T, C.T @ C): written out once, the other
        // operand its transposed view, so the kernel sees one storage (a symmetric product over
        // one set of packed rows).
        if (a.shared_mapper() && a.shared_mapper() == b.shared_mapper() && a.is_transposed() != b.is_transposed() &&
            (sa != Structure::DENSE || sb != Structure::DENSE)) {
            const MatrixBase& stored = a.is_transposed() ? b : a;  // the untransposed one
            const auto d = write_out(stored);
            const auto dt = d->transpose();
            cpu::matmul(a.is_transposed() ? *dt : *d, a.is_transposed() ? *d : *dt, *res);
            return res;
        }
        std::unique_ptr<MatrixBase> ha = sa == Structure::DENSE ? nullptr : write_out(a);
        std::unique_ptr<MatrixBase> hb = sb == Structure::DENSE ? nullptr : write_out(b);
        cpu::matmul(ha ? *ha : a, hb ? *hb : b, *res);
        return res;
    }
    if (bit_ready(a) && sa == Structure::DENSE && mm_dense_ready(b, r) &&
        (r == DataType::FLOAT64 || r == DataType::FLOAT32 || r == DataType::INT32 || r == DataType::INT16)) {
        const core::Plan plan = route_plan(r, Structure::DENSE);
        auto res = ObjectFactory::create_matrix(m, n, r, Structure::DENSE);
        // mm_dense_ready lets a window through for the BLAS kernel, which reads it with its base's
        // stride; the bit kernel reads whole storage, so a window is written out first (a 4 x 2
        // window of float32 raised the kernel's contract error).
        const auto hb = b.is_subview() ? convert(b, r) : nullptr;
        cpu::matmul(a, hb ? *hb : b, *res);
        return res;
    }

    // R3 triangular. Operands are brought to TriangularMatrix<r> (cast keeps the structure);
    // a lower or windowed triangular operand is not upper triangular and goes dense. A half result
    // is computed in float32 / complex64 and rounded once, as the dense product (R5), so
    // matrix_power of a float16 triangle does not store its zeros.
    const DataType tc = promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    if (sa == Structure::TRIANGULAR && sb == Structure::TRIANGULAR && mm_has_triangular_kernel(tc) &&
        !a.is_transposed() && !b.is_transposed() && !a.is_subview() && !b.is_subview()) {
        std::unique_ptr<MatrixBase> ha = mm_triangular_ready(a, tc) ? nullptr : convert(a, tc, Keep::Structure);
        std::unique_ptr<MatrixBase> hb = mm_triangular_ready(b, tc) ? nullptr : convert(b, tc, Keep::Structure);
        const MatrixBase& A = ha ? *ha : a;
        const MatrixBase& B = hb ? *hb : b;
        if (mm_triangular_ready(A, tc) && mm_triangular_ready(B, tc)) {
            // The call's plan before the result is placed: A and B read, the triangle placed by it;
            // a float or complex triangle's ?gemm scratch (two dense copies and a row block,
            // cpu triangular_gemm) its working memory. (An integer one sums row by row in the
            // pool's per-row buffers.)
            const uint64_t block = std::min<uint64_t>(m, std::max<uint64_t>(128, (m / 8 + 63) / 64 * 64));
            const uint64_t scratch = !mm_int(tc) && m >= 128 ? 2 * result_bytes_of(m, m, tc, Structure::DENSE) +
                                                                  result_bytes_of(block, m, tc, Structure::DENSE)
                                                            : 0;
            const core::Plan plan = route_plan(tc, Structure::TRIANGULAR, scratch);
            // Upper x upper; the diagonal is a(i,i) b(i,i), stored only if both have one.
            auto res = mm_make_triangular(tc, m, cls::stored_diagonal(A) && cls::stored_diagonal(B));
            cpu::matmul(A, B, *res);
            if (tc != r) return convert(*res, r, Keep::Structure);
            return res;
        }
    }

    // R4 diagonal: the typed diagonal reader (any dtype); integer products are exact (128 bits)
    // and raise when they leave the result dtype.
    if (sa == Structure::DIAGONAL && sb == Structure::DIAGONAL && m == n && r != DataType::BIT &&
        !a.is_subview() && !b.is_subview()) {
        auto res = ObjectFactory::create_matrix(m, n, r, Structure::DIAGONAL);
        auto write = [&](auto&& value_at) {
            visit_matrix(*res, [&](auto& typed) {
                using E = std::decay_t<decltype(typed.get(0, 0))>;
                if constexpr (requires { typed.set_diagonal(uint64_t{0}, E{}); }) {
                    for (uint64_t i = 0; i < m; ++i) typed.set_diagonal(i, value_at.template operator()<E>(i));
                } else {
                    throw std::logic_error("matmul: diagonal result has no typed setter");
                }
            });
        };
        if (mm_int(r)) {
            std::vector<int64_t> x(m), y(m);
            read_diagonal(a, x.data());
            read_diagonal(b, y.data());
            const bool u64 = r == DataType::UINT64;
            // Compared exactly, in 128 bits (as doubles, 2**63, one past INT64_MAX, passed the
            // check and wrapped).
            const IntRange lim = dtype_range(r);
            const int128 lo = lim.lo, hi = lim.hi;
            std::vector<int128> p(m);
            for (uint64_t i = 0; i < m; ++i) {
                // (uint64 products reach 2^128: checked, as in int_dot.)
                const bool wide = u64 ? mul_overflow(static_cast<int128>(static_cast<uint64_t>(x[i])),
                                                     static_cast<int128>(static_cast<uint64_t>(y[i])), &p[i])
                                      : mul_overflow(static_cast<int128>(x[i]), static_cast<int128>(y[i]), &p[i]);
                if (wide || p[i] < lo || p[i] > hi) {
                    throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                }
            }
            debug_trace::set_last("cpu.matmul.diagonal");
            write([&]<typename E>(uint64_t i) { return diag_elem_from_int<E>(p[i]); });
            return res;
        } else if (is_complex_dtype(r)) {
            std::vector<std::complex<double>> x(m), y(m);
            read_diagonal(a, x.data());
            read_diagonal(b, y.data());
            debug_trace::set_last("cpu.matmul.diagonal");
            write([&]<typename E>(uint64_t i) { return rules::Rules<E>::from_complex(x[i] * y[i]); });
            return res;
        } else {
            std::vector<double> x(m), y(m);
            read_diagonal(a, x.data());
            read_diagonal(b, y.data());
            debug_trace::set_last("cpu.matmul.diagonal");
            write([&]<typename E>(uint64_t i) { return rules::Rules<E>::from_complex(std::complex<double>(x[i] * y[i], 0.0)); });
            return res;
        }
    }

    // R4b diagonal x triangular: D @ T scales row i of T by d_i, T @ D column j by d_j, so the
    // result is a triangle of T's orientation and diagonal flag (not a dense n x n product).
    // Integer products are exact (128 bits) and raise when they leave the result dtype;
    // as in R4, structural zeros are skipped (0 * inf would have been nan).
    {
        const bool d_tri = sa == Structure::DIAGONAL && sb == Structure::TRIANGULAR;
        const bool tri_d = sa == Structure::TRIANGULAR && sb == Structure::DIAGONAL;
        if ((d_tri || tri_d) && m == n && a.rows() == a.cols() && r != DataType::BIT && !a.is_subview() && !b.is_subview()) {
            const MatrixBase& D = d_tri ? a : b;
            const MatrixBase& T = d_tri ? b : a;
            const bool hd = cls::stored_diagonal(T);
            const bool lower = T.is_transposed();
            MatrixOptions opts;
            opts.has_diagonal = hd;
            auto res = make_matrix(Structure::TRIANGULAR, r, m, n, "", opts);
            res->set_transposed(lower);
            auto stored = [&](uint64_t i, uint64_t j) { return lower ? (hd ? j <= i : j < i) : (hd ? j >= i : j > i); };
            auto run = [&](auto wtag) -> bool {
                using W = typename decltype(wtag)::type;
                std::vector<W> d(m);
                read_diagonal(D, d.data());
                const uint64_t block = std::max<uint64_t>(1, (uint64_t{1} << 16) / std::max<uint64_t>(n, 1));
                std::vector<W> rows(std::min(block, m) * n);
                const IntRange lim = dtype_range(r);
                const DiagBounds bounds{r == DataType::UINT64, lim.lo, lim.hi};  // ({0, 0} when r is no integer dtype)
                bool ok = true;
                visit_matrix(*res, [&](auto& typed) {
                    using E = std::decay_t<decltype(typed.get(0, 0))>;
                    if constexpr (requires { typed.set(uint64_t{0}, uint64_t{0}, E{}); }) {
                        for (uint64_t i0 = 0; i0 < m; i0 += block) {
                            const uint64_t i1 = std::min(m, i0 + block);
                            read_rows(T, i0, i1, rows.data());
                            for (uint64_t i = i0; i < i1; ++i)
                                for (uint64_t j = 0; j < n; ++j) {
                                    if (!stored(i, j)) continue;
                                    E e{};
                                    // (r as the rounding dtype: from_complex rounds to it anyway)
                                    if (!diag_product(d_tri ? d[i] : d[j], rows[(i - i0) * n + j], r, bounds, e))
                                        throw std::overflow_error("Integer matmul overflow: result does not fit in output dtype");
                                    typed.set(i, j, e);
                                }
                        }
                    } else {
                        ok = false;
                    }
                });
                return ok;
            };
            const bool done = mm_int(r) ? run(type_tag<int64_t>{})
                            : is_complex_dtype(r) ? run(type_tag<std::complex<double>>{}) : run(type_tag<double>{});
            if (done) {
                debug_trace::set_last("cpu.matmul.diagonal_triangular");
                return res;
            }
        }
    }

    // R4c diagonal x any other class (dense, the symmetric family, a scaled or windowed view): D @ X
    // scales row i of X by d_i, X @ D column j by d_j; a rectangular identity is a diagonal of
    // ones, the rows (columns) past it 0. Structural zeros are skipped, as in R4 / R4b. R5 would
    // write D out n x n and run a GEMM, far slower than d[:, None] * A. The values are R5's
    // (diag_dense_fill).
    {
        auto diag_like = [](const MatrixBase& x) {
            return !x.is_subview() && ((x.get_structure() == Structure::DIAGONAL && x.rows() == x.cols()) ||
                                       x.get_structure() == Structure::IDENTITY);
        };
        const bool left = diag_like(a) && !diag_like(b);
        const bool right = !left && diag_like(b) && !diag_like(a);
        if ((left || right) && r != DataType::BIT && m > 0 && n > 0) {
            // Zeroed only when rows or columns lie past the diagonal (a rectangular identity).
            const uint64_t nd = std::min((left ? a : b).rows(), (left ? a : b).cols());
            std::unique_ptr<MatrixBase> res;
            {
                std::optional<UninitializedStorage> u;
                if (nd >= (left ? m : n) && r != DataType::BIT) u.emplace();
                res = ObjectFactory::create_matrix(m, n, r, Structure::DENSE);
            }
            const bool done = mm_int(r) ? diag_dense_product<int64_t>(left ? a : b, left ? b : a, left, r, *res)
                            : is_complex_dtype(r)
                                ? diag_dense_product<std::complex<double>>(left ? a : b, left ? b : a, left, r, *res)
                                : diag_dense_product<double>(left ? a : b, left ? b : a, left, r, *res);
            if (done) {
                debug_trace::set_last("cpu.matmul.diagonal_dense");
                return res;
            }
        }
    }

    // R5 dense.
    const DataType c = promotion::compute_dtype_for(r, r, promotion::Compute::Arithmetic);
    // A thin product (a few columns) whose A is not stored as DenseMatrix<c>: A's rows read in c a
    // block at a time, B whole, in one pass (cpu::product_panels), where A was written out whole in
    // c first (catalog 556). (A thin B is converted: small.) A transposed dense A is converted (its
    // stored order).
    if (is_blas_dtype(c) && n <= static_cast<uint64_t>(ooc::kThinColumns) && m > 1 && a.cols() > 1 &&
        !mm_dense_ready(a, c) && !(a.get_structure() == Structure::DENSE && a.is_transposed())) {
        const core::Plan plan = entry_plan({&a, &b}, panel_cost(cpu::panel_route(a, b, c), m * n, c));
        auto res = mm_dense_result(dest, a, b, m, n, c, Structure::DENSE);
        cpu::product_panels(a, b, *res);
        if (c != r) return convert(*res, r, Keep::Structure);
        return res;
    }
    const core::Plan plan = entry_plan({&a, &b}, matmul_cost(a, b, c, r));
    // Operands as DenseMatrix<c> (mm_dense_operand). One operand used twice (A @ A) is written
    // out once; a symmetric one is S @ S^T, one stored matrix with its transpose (?syrk).
    const bool same = &a == &b;
    std::unique_ptr<MatrixBase> ha = mm_dense_operand(a, c);
    std::unique_ptr<MatrixBase> hb = same ? nullptr : mm_dense_operand(b, c);
    const MatrixBase& A = ha ? *ha : a;
    std::unique_ptr<MatrixBase> at = same && ha && sa == Structure::SYMMETRIC ? ha->transpose() : nullptr;
    const MatrixBase& B = same ? (at ? *at : A) : (hb ? *hb : b);
    auto res = mm_dense_result(dest, a, b, m, n, c, packed_product(a, b, c));
    cpu::matmul(A, B, *res, tiled_work(plan));
    if (c != r) return convert(*res, r, Keep::Structure);
    return res;
}

std::unique_ptr<MatrixBase> dense_product_sum(std::span<const std::pair<const MatrixBase*, const MatrixBase*>> terms) {
    if (terms.size() < 2) return nullptr;
    const MatrixBase& a0 = *terms[0].first;
    const MatrixBase& b0 = *terms[0].second;
    const DataType c = promotion::resolve(promotion::BinaryOp::Matmul, a0.get_data_type(), b0.get_data_type()).result_dtype;
    if (!is_blas_dtype(c)) return nullptr;
    const uint64_t m = a0.rows(), n = b0.cols();
    for (const auto& [a, b] : terms) {
        if (a->rows() != m || b->cols() != n || a->cols() != b->rows()) throw std::invalid_argument("Dimension mismatch");
        for (const MatrixBase* x : {a, b}) {
            const auto mp = x->shared_mapper();
            if (!mp || mp->is_pending() || !mm_dense_ready(*x, c) || x->get_scalar() != std::complex<double>(1.0, 0.0))
                return nullptr;
        }
    }
    // Each term under its own product's plan (its route, its working memory claimed). The result
    // is made under the first term's, whose cost declares it (placed from that plan's claim),
    // not before any plan. (A plan over the whole sum with the terms' nested in it would let each
    // term count the result's part of that claim as its own working memory: MemoryPlan.cpp.)
    std::unique_ptr<MatrixBase> res;
    for (size_t t = 0; t < terms.size(); ++t) {
        const auto& [a, b] = terms[t];
        const core::Plan plan = entry_plan({a, b}, matmul_cost(*a, *b, c, c));
        if (t == 0) {
            std::optional<UninitializedStorage> u;
            if (m > 1 && n > 1 && a0.cols() > 0) u.emplace();  // the first term's ?gemm writes every element
            res = ObjectFactory::create_matrix(m, n, c, Structure::DENSE);
        }
        cpu::matmul(*a, *b, *res, tiled_work(plan), t > 0);
    }
    return res;
}

}  // namespace pycauset
