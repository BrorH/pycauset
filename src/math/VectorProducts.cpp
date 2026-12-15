// Products of two vectors (dot, cross) and the norms.
#include "LinearAlgebraShared.hpp"

namespace pycauset {

// a . b of two dense vectors of one dtype with any views (factors, conjugation), in Acc (double
// for real dtypes, complex<double> for complex ones): fixed blocks in parallel, each element
// through the view rule (ViewValue.hpp) straight from storage, summed in block order. NumPy
// scales each element first too; this keeps the scaled values in double (complex64 times a
// factor: not rounded to complex64 first). The vectors are not copied whole: an operand-sized
// buffer costs its page faults (about 3 ms for 8 MB). Null: not this case.
template <typename Acc>
static std::optional<Acc> dot_views(const VectorBase& a, const VectorBase& b) {
    constexpr bool kComplexAcc = std::is_same_v<Acc, std::complex<double>>;
    const DataType dt = a.get_data_type();
    if (dt != b.get_data_type() || dt == DataType::BIT || a.get_structure() != Structure::VECTOR ||
        b.get_structure() != Structure::VECTOR || is_complex_dtype(dt) != kComplexAcc)
        return std::nullopt;
    if constexpr (!kComplexAcc)
        if (a.get_scalar().imag() != 0.0 || b.get_scalar().imag() != 0.0) return std::nullopt;
    std::optional<Acc> out;
    visit_dtype(dt, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (!std::is_same_v<T, bool>) {
            const auto* va = dynamic_cast<const DenseVector<T>*>(&a);
            const auto* vb = dynamic_cast<const DenseVector<T>*>(&b);
            if (!va || !vb) return;
            const T* x = va->data();
            const T* y = vb->data();
            const std::complex<double> sa = a.get_scalar(), sb = b.get_scalar();
            const bool ca = a.is_conjugated(), cb = b.is_conjugated();
            const uint64_t n = a.size();
            constexpr uint64_t kBlock = uint64_t{1} << 14;
            const uint64_t blocks = (n + kBlock - 1) / kBlock;
            std::vector<Acc> part(std::max<uint64_t>(blocks, 1), Acc(0));
            ParallelFor(0, blocks, [&](size_t blk) {
                const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
                // 256 viewed values of each operand into small buffers, then a reduction the
                // compiler vectorizes with several accumulators (omp simd): one accumulator per
                // product ran at the add latency (a scaled complex128 dot 2.1 ms at 2^20, NumPy).
                constexpr uint64_t kChunk = 256;
                if constexpr (kComplexAcc) {
                    double pr[kChunk], pi[kChunk], qr[kChunk], qi[kChunk];
                    double sr = 0.0, si = 0.0;
                    for (uint64_t c0 = i0; c0 < i1; c0 += kChunk) {
                        const uint64_t len = std::min(kChunk, i1 - c0);
                        for (uint64_t k = 0; k < len; ++k) {
                            const std::complex<double> p = view_value(x[c0 + k], sa, ca), q = view_value(y[c0 + k], sb, cb);
                            pr[k] = p.real(); pi[k] = p.imag(); qr[k] = q.real(); qi[k] = q.imag();
                        }
#pragma omp simd reduction(+ : sr, si)
                        for (uint64_t k = 0; k < len; ++k) {
                            sr += pr[k] * qr[k] - pi[k] * qi[k];  // NumPy's plain product
                            si += pr[k] * qi[k] + pi[k] * qr[k];
                        }
                    }
                    part[blk] = Acc(sr, si);
                } else {
                    double pv[kChunk], qv[kChunk];
                    double s0 = 0.0;
                    for (uint64_t c0 = i0; c0 < i1; c0 += kChunk) {
                        const uint64_t len = std::min(kChunk, i1 - c0);
                        for (uint64_t k = 0; k < len; ++k) {
                            pv[k] = view_value(x[c0 + k], sa, ca).real();
                            qv[k] = view_value(y[c0 + k], sb, cb).real();
                        }
#pragma omp simd reduction(+ : s0)
                        for (uint64_t k = 0; k < len; ++k) s0 += pv[k] * qv[k];
                    }
                    part[blk] = s0;
                }
            });
            Acc acc(0);
            for (const Acc& p : part) acc += p;
            out = acc;
        }
    });
    if (out) debug_trace::set_last("cpu.dot.views");
    return out;
}

// a . b in float64 for two real vectors whose dot is float64 (dot() below): the dense kernel
// (fixed blocks, thread-count independent), the unit-vector rule, the typed reader.
static double dot_real(const VectorBase& a, const VectorBase& b) {
    const auto dt_a = a.get_data_type();
    const auto dt_b = b.get_data_type();
    auto plain = [](const VectorBase& v) {
        return v.get_structure() == Structure::VECTOR && v.get_scalar() == std::complex<double>(1.0, 0.0);
    };
    if (plain(a) && plain(b) && dt_a == dt_b && (dt_a == DataType::FLOAT64 || dt_a == DataType::FLOAT32)) {
        return ComputeContext::instance().get_device()->dot(a, b);
    }
    if (const auto r = dot_views<double>(a, b)) return *r;
    // A unit vector (finite factor): sum_i u_i y_i is u_k y_k plus terms 0 * y_i, which are 0
    // unless y_i is inf or NaN (then NaN, as NumPy computes them). Same value as the full loop
    // below (it accumulates from +0.0, so a -0.0 product gives +0.0 there too); O(n) reads of y
    // instead of per-element virtual reads of both.
    const auto* ua = dynamic_cast<const UnitVector*>(&a);
    const auto* ub = dynamic_cast<const UnitVector*>(&b);
    if (ua && ub) {  // two unit vectors: one product or none (exact)
        const std::complex<double> x = ua->active_value(), y = ub->active_value();
        if (std::isfinite(x.real()) && std::isfinite(y.real())) {
            debug_trace::set_last("cpu.dot.unit");
            return ua->get_active_index() == ub->get_active_index() ? 0.0 + x.real() * y.real() : 0.0;
        }
    }
    if (const UnitVector* u = ua ? ua : ub) {
        const VectorBase& o = ua ? b : a;
        const std::complex<double> uk = u->active_value();
        const std::complex<double> so = o.get_scalar();
        auto in_place = [&](auto tag) -> std::optional<double> {
            using T = typename decltype(tag)::type;
            const auto* v = dynamic_cast<const DenseVector<T>*>(&o);
            if (!v || so.imag() != 0.0 || o.is_conjugated()) return std::nullopt;
            const T* __restrict p = v->data();
            const double f = so.real();
            const uint64_t k = u->get_active_index(), n = o.size();
            const double yk = static_cast<double>(p[k]) * f;
            // Are all y_i, i != k, finite? One vectorizable pass; a second only when some value
            // is not finite and it may be y_k itself.
            // y * 0 is 0 for finite y and NaN otherwise: a sum of those is NaN iff some y is not
            // finite, and the sum vectorizes (an isfinite test per element did not).
            std::atomic<bool> all{true};
            ParallelForRange(0, n, [&](size_t i0, size_t i1) {
                const T* __restrict q = p;
                if (f == 1.0) {
                    // Unscaled: y is not finite iff its exponent bits are all set (integer
                    // compares vectorize; the floating-point sum below does not).
                    // The exponent is in the high 32-bit word (little-endian); 32-bit compares
                    // vectorize on every x86-64, 64-bit ones need SSE4.1.
                    static_assert(std::endian::native == std::endian::little);
                    constexpr uint32_t E = sizeof(T) == 8 ? 0x7ff00000u : 0x7f800000u;
                    constexpr size_t W = sizeof(T) / 4, HI = W - 1;
                    const uint32_t* __restrict w = reinterpret_cast<const uint32_t*>(q);
                    uint32_t hit = 0;
                    for (size_t i = i0; i < i1; ++i) hit |= static_cast<uint32_t>((w[i * W + HI] & E) == E);
                    if (hit) all = false;
                    return;
                }
                double z0 = 0, z1 = 0, z2 = 0, z3 = 0;
                size_t i = i0;
                for (; i + 4 <= i1; i += 4) {
                    z0 += static_cast<double>(q[i]) * f * 0.0; z1 += static_cast<double>(q[i + 1]) * f * 0.0;
                    z2 += static_cast<double>(q[i + 2]) * f * 0.0; z3 += static_cast<double>(q[i + 3]) * f * 0.0;
                }
                for (; i < i1; ++i) z0 += static_cast<double>(q[i]) * f * 0.0;
                if (std::isnan((z0 + z1) + (z2 + z3))) all = false;
            });
            bool finite = all;
            if (!all && !std::isfinite(yk)) {
                finite = true;
                for (uint64_t i = 0; i < n; ++i)
                    if (i != k && !std::isfinite(static_cast<double>(p[i]) * f)) { finite = false; break; }
            }
            debug_trace::set_last("cpu.dot.unit");
            return finite ? 0.0 + uk.real() * yk : std::numeric_limits<double>::quiet_NaN();
        };
        if (std::isfinite(uk.real())) {
            if (o.get_data_type() == DataType::FLOAT64)
                if (auto r = in_place(type_tag<double>{})) return *r;
            if (o.get_data_type() == DataType::FLOAT32)
                if (auto r = in_place(type_tag<float>{})) return *r;
        }
        if (std::isfinite(uk.real()) && dynamic_cast<const UnitVector*>(&o) == nullptr) {
            std::vector<double> y(o.size());
            if (read_rows(*as_row_matrix(o), 0, 1, y.data())) {
                const uint64_t k = u->get_active_index();
                bool finite = true;
                for (uint64_t i = 0; i < y.size(); ++i) finite &= i == k || std::isfinite(y[i]);
                debug_trace::set_last("cpu.dot.unit");
                return finite ? 0.0 + uk.real() * y[k] : std::numeric_limits<double>::quiet_NaN();
            }
        }
    }
    // Every other dtype and view: the typed row reader over the 1 x n bridge, summed in fixed
    // blocks in parallel, added in block order (one thread summed 2^20 products: a scaled
    // float64 dot 8.1 ms, NumPy 0.17).
    std::vector<double> x(a.size()), y(b.size());
    if (read_rows(*as_row_matrix(a), 0, 1, x.data()) && read_rows(*as_row_matrix(b), 0, 1, y.data())) {
        debug_trace::set_last("cpu.dot.typed");
        constexpr uint64_t kBlock = uint64_t{1} << 14;
        const uint64_t n = x.size(), blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> part(std::max<uint64_t>(blocks, 1), 0.0);
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
            const double* __restrict xp = x.data();
            const double* __restrict yp = y.data();
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            uint64_t i = i0;
            for (; i + 4 <= i1; i += 4) {
                s0 += xp[i] * yp[i]; s1 += xp[i + 1] * yp[i + 1];
                s2 += xp[i + 2] * yp[i + 2]; s3 += xp[i + 3] * yp[i + 3];
            }
            for (; i < i1; ++i) s0 += xp[i] * yp[i];
            part[blk] = (s0 + s1) + (s2 + s3);
        });
        double acc = 0.0;
        for (const double p : part) acc += p;
        return acc;
    }
    throw std::logic_error("dot: the typed reader could not read a real vector");
}

// Integer dot (the 1-D case of matmul, same dtype rule): the exact sum of products, blocks in
// parallel, read in place for two plain dense vectors of one dtype and through the typed reader
// otherwise; int64 accumulation where the bound fits int64, 128 bits elsewhere (not as a 1 x n @
// n x 1 product, which would write the transposed column out and run the general integer
// kernel). `length`, when given, is the length the dtype is chosen for (unit vectors'
// short proxies stand for the full vectors: the same values, the full length's dtype).
static std::unique_ptr<MatrixBase> int_dot(const VectorBase& a, const VectorBase& b, DataType r, uint64_t length = 0) {
    const auto ra = int_range(a), rb = int_range(b);
    if (!ra || !rb) return nullptr;
    const uint64_t n = a.size();
    const DataType target = product_int_dtype(*ra, *rb, length ? length : n, r);
    const bool fits64 = bounded_int_dtype(range_scale(range_mul(*ra, *rb), n), DataType::INT64).has_value();
    const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
    constexpr uint64_t kBlock = uint64_t{1} << 14;
    const uint64_t blocks = (n + kBlock - 1) / kBlock;
    std::vector<int128> part(std::max<uint64_t>(blocks, 1), int128{0});
    std::atomic<bool> wide_overflow{false};  // a product or sum past 128 bits: past any dtype
    auto run = [&](auto xp, auto yp) {  // element readers: i -> int128
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
            if (fits64) {
                int64_t acc = 0;  // the bound fits int64: no partial sum can leave it
                for (uint64_t i = i0; i < i1; ++i) acc += static_cast<int64_t>(xp(i)) * static_cast<int64_t>(yp(i));
                part[blk] = int128{acc};
            } else {
                // uint64 products reach 2^128: checked (unchecked was undefined, UBSan).
                int128 acc{0}, p;
                for (uint64_t i = i0; i < i1; ++i) {
                    if (mul_overflow(xp(i), yp(i), &p) || add_overflow(acc, p, &acc)) {
                        wide_overflow = true;
                        return;
                    }
                }
                part[blk] = acc;
            }
        });
    };
    bool done = false;
    const bool plain = a.get_scalar() == std::complex<double>(1.0, 0.0) && b.get_scalar() == std::complex<double>(1.0, 0.0) &&
                       a.get_data_type() == b.get_data_type() && a.get_data_type() != DataType::BIT;
    if (plain) {
        visit_dtype(a.get_data_type(), [&](auto tag) {
            using T = typename decltype(tag)::type;
            if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                const auto* da = dynamic_cast<const DenseVector<T>*>(&a);
                const auto* db = dynamic_cast<const DenseVector<T>*>(&b);
                if (!da || !db) return;
                const T* x = da->data();
                const T* y = db->data();
                run([x](uint64_t i) { return int128{x[i]}; }, [y](uint64_t i) { return int128{y[i]}; });
                done = true;
            }
        });
    }
    if (!done) {
        std::vector<int64_t> x(n), y(n);
        if (!read_rows(*as_row_matrix(a), 0, 1, x.data()) || !read_rows(*as_row_matrix(b), 0, 1, y.data())) return nullptr;
        auto rd = [](const std::vector<int64_t>& v, bool u) {
            return [&v, u](uint64_t i) { return u ? int128{static_cast<uint64_t>(v[i])} : int128{v[i]}; };
        };
        run(rd(x, ua), rd(y, ub));
    }
    int128 total{0};
    for (const auto& p : part)  // block order: deterministic
        if (add_overflow(total, p, &total)) wide_overflow = true;
    // The message names the type the value bounds chose: a non-negative result past int64 raises
    // when the bound reaches below zero (it named no type).
    const std::string past = std::string("dot: the exact result does not fit ") + dtype_name(target) +
                             ", the type the operands' value bounds give; convert an operand first (e.g. to float64)";
    if (wide_overflow) throw std::overflow_error(past);
    IntRange tr{total, total};
    if (bounded_int_dtype(tr, target) != target) throw std::overflow_error(past);
    debug_trace::set_last("cpu.dot.int");
    auto out = ObjectFactory::create_matrix(1, 1, target, Structure::DENSE, std::string());
    visit_dtype(target, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) static_cast<DenseMatrix<T>&>(*out).data()[0] = static_cast<T>(total);
    });
    return out;
}

// Complex dot of two plain dense vectors of one complex dtype (complex64 / complex128; no factor,
// no conjugation): fixed blocks summed in double in block order (deterministic, as the real
// dot), each product NumPy's plain formula. Through the 1 x n @ n x 1 product the column was
// written out first: 0.05x NumPy at n = 2^20.
static std::unique_ptr<MatrixBase> complex_dot(const VectorBase& a, const VectorBase& b, DataType r) {
    if (a.get_data_type() != b.get_data_type() || a.get_data_type() != r) return nullptr;
    // complex32: blocks of halves widened to floats (F16C where the CPU has it), summed in double
    // and rounded once to the half type (as the half matvec), not the general 1 x n @ n x 1
    // product.
    if (r == DataType::COMPLEX_FLOAT16) {
        const auto* da = dynamic_cast<const DenseVector<complex_half>*>(&a);
        const auto* db = dynamic_cast<const DenseVector<complex_half>*>(&b);
        const auto one = std::complex<double>(1.0, 0.0);
        if (!da || !db || a.get_scalar() != one || b.get_scalar() != one) return nullptr;
        const bool ca = a.is_conjugated(), cb = b.is_conjugated();
        const bool one_conj = ca != cb, both_conj = ca && cb;
        const auto* x = reinterpret_cast<const uint16_t*>((cb && !ca) ? db->data() : da->data());
        const auto* y = reinterpret_cast<const uint16_t*>((cb && !ca) ? da->data() : db->data());
        const uint64_t n = a.size();
        constexpr uint64_t kBlock = 4096;
        const uint64_t blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> re(std::max<uint64_t>(blocks, 1), 0.0), im(std::max<uint64_t>(blocks, 1), 0.0);
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock), len = i1 - i0;
            float fx[2 * kBlock], fy[2 * kBlock];
            cpu_detail::halves_to_floats(x + 2 * i0, fx, 2 * len);
            cpu_detail::halves_to_floats(y + 2 * i0, fy, 2 * len);
            const double cx = one_conj ? -1.0 : 1.0;
            // Four independent sums (a single chain of double additions ran at 1.1 ms for 2^20).
            double sr[4] = {0.0, 0.0, 0.0, 0.0}, si[4] = {0.0, 0.0, 0.0, 0.0};
            uint64_t k = 0;
            for (; k + 4 <= len; k += 4)
                for (int l = 0; l < 4; ++l) {
                    const uint64_t e = 2 * (k + l);
                    const double xr = fx[e], xi = cx * fx[e + 1], yr = fy[e], yi = fy[e + 1];
                    sr[l] += xr * yr - xi * yi;
                    si[l] += xr * yi + xi * yr;
                }
            for (; k < len; ++k) {
                const double xr = fx[2 * k], xi = cx * fx[2 * k + 1], yr = fy[2 * k], yi = fy[2 * k + 1];
                sr[0] += xr * yr - xi * yi;
                si[0] += xr * yi + xi * yr;
            }
            re[blk] = (sr[0] + sr[1]) + (sr[2] + sr[3]);
            im[blk] = (si[0] + si[1]) + (si[2] + si[3]);
        });
        double sr = 0.0, si = 0.0;
        for (uint64_t k = 0; k < blocks; ++k) { sr += re[k]; si += im[k]; }
        if (both_conj) si = -si;
        auto res = std::make_unique<DenseMatrix<complex_half>>(1, 1, std::string());
        res->data()[0] = complex_half(std::complex<double>(sr, si));
        debug_trace::set_last("cpu.dot.complex32");
        return res;
    }
    // Conjugated operands too (not the generic product, which is far slower): conj is exact, so conj(x) . y is ?dotc's sum, x . conj(y) the same with
    // the operands swapped, and conj(x) . conj(y) = conj(x . y). With a factor other than 1 each
    // element goes through the view rule first, as NumPy scales each element (dot_views).
    if (a.get_scalar() != std::complex<double>(1.0, 0.0) || b.get_scalar() != std::complex<double>(1.0, 0.0)) {
        // A factor: each element through the view rule (dot_views).
        const auto z = dot_views<std::complex<double>>(a, b);
        if (!z) return nullptr;
        if (r == DataType::COMPLEX_FLOAT64) {
            auto res = std::make_unique<DenseMatrix<std::complex<double>>>(1, 1, std::string());
            res->data()[0] = *z;
            return res;
        }
        auto res = std::make_unique<DenseMatrix<std::complex<float>>>(1, 1, std::string());
        res->data()[0] = std::complex<float>(*z);
        return res;
    }
    const bool ca = a.is_conjugated(), cb = b.is_conjugated();
    std::unique_ptr<MatrixBase> out;
    auto run = [&](auto tag) {
        using C = typename decltype(tag)::type;
        const auto* da = dynamic_cast<const DenseVector<C>*>(&a);
        const auto* db = dynamic_cast<const DenseVector<C>*>(&b);
        if (!da || !db) return;
        // x . y with x the conjugated one when exactly one is (dotc conjugates its first operand).
        const C* x = (cb && !ca) ? db->data() : da->data();
        const C* y = (cb && !ca) ? da->data() : db->data();
        const bool one_conj = ca != cb, both_conj = ca && cb;
        const uint64_t n = a.size();
        constexpr uint64_t kBlock = 8192;
        const uint64_t blocks = (n + kBlock - 1) / kBlock;
        std::vector<double> re(std::max<uint64_t>(blocks, 1), 0.0), im(std::max<uint64_t>(blocks, 1), 0.0);
        ParallelFor(0, blocks, [&](size_t blk) {
            const uint64_t i0 = blk * kBlock, i1 = std::min(n, i0 + kBlock);
            if constexpr (std::is_same_v<C, std::complex<double>>) {
                // complex128: BLAS zdotu per block (its AVX kernel; the plain loop ran at 0.35x NumPy).
                std::complex<double> d;
                if (one_conj) cblas_zdotc_sub(static_cast<blas_int>(i1 - i0), x + i0, 1, y + i0, 1, &d);
                else cblas_zdotu_sub(static_cast<blas_int>(i1 - i0), x + i0, 1, y + i0, 1, &d);
                re[blk] = d.real();
                im[blk] = d.imag();
                return;
            }
            const double cx = one_conj ? -1.0 : 1.0;  // conj(x): x's imaginary parts negated
            double sr = 0.0, si = 0.0;
            for (uint64_t i = i0; i < i1; ++i) {
                const double xr = x[i].real(), xi = cx * x[i].imag(), yr = y[i].real(), yi = y[i].imag();
                sr += xr * yr - xi * yi;
                si += xr * yi + xi * yr;
            }
            re[blk] = sr;
            im[blk] = si;
        });
        double sr = 0.0, si = 0.0;
        for (uint64_t k = 0; k < blocks; ++k) { sr += re[k]; si += im[k]; }
        if (both_conj) si = -si;  // conj(x) . conj(y) = conj(x . y)
        auto res = std::make_unique<DenseMatrix<C>>(1, 1, std::string());
        res->data()[0] = C(static_cast<typename C::value_type>(sr), static_cast<typename C::value_type>(si));
        out = std::move(res);
    };
    if (r == DataType::COMPLEX_FLOAT64) run(type_tag<std::complex<double>>{});
    else if (r == DataType::COMPLEX_FLOAT32) run(type_tag<std::complex<float>>{});
    if (out) debug_trace::set_last("cpu.dot.complex");
    return out;
}

std::unique_ptr<MatrixBase> dot(const VectorBase& a, const VectorBase& b) {
    if (a.size() != b.size()) throw std::invalid_argument("dot: vector sizes differ");
    if (uint64_with_signed(a.get_data_type(), b.get_data_type())) {
        auto row = as_row_matrix(a);
        auto col = as_row_matrix(b);
        col->set_transposed(true);  // n x 1
        return dispatch_matmul(*row, *col);
    }
    // Two unit vectors: the dot of one-hot proxies of length 3 (the same dtype and views: the same
    // products; the other terms are exact zeros, which add nothing). Writing both out first
    // is far slower at 2^20 elements. An integer
    // result's dtype depends on the length: the proxies' dot takes the full length's.
    if (a.get_structure() == Structure::UNIT_VECTOR && b.get_structure() == Structure::UNIT_VECTOR && a.size() > 3) {
        const DataType r0 = promotion::resolve(promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type()).result_dtype;
        auto proxy = [](const VectorBase& u, uint64_t idx) {
            auto p = std::make_unique<UnitVector>(3, idx, std::string(), u.get_data_type());
            p->set_scalar(u.get_scalar());
            p->set_conjugated(u.is_conjugated());
            return p;
        };
        const uint64_t ka = static_cast<const UnitVector&>(a).get_active_index();
        const uint64_t kb = static_cast<const UnitVector&>(b).get_active_index();
        const auto pa = proxy(a, 0), pb = proxy(b, ka == kb ? 0 : 1);
        if (is_real_float_dtype(r0) || is_complex_dtype(r0)) return dot(*pa, *pb);
        if (is_int_dtype(r0) && !(a.get_data_type() == DataType::BIT && b.get_data_type() == DataType::BIT))
            if (auto out = int_dot(*pa, *pb, r0, a.size())) return out;
    }
    // One rule with matmul (three implementations; the integer one in the
    // binding returned exact Python ints past int64 where matmul raises, and bool . bool was
    // computed apart): the result dtype is matmul's, and every dtype but float64 is the 1-D
    // case of matmul, 1 x n @ n x 1.
    const DataType r = promotion::resolve(promotion::BinaryOp::Matmul, a.get_data_type(), b.get_data_type()).result_dtype;
    if (r == DataType::FLOAT64 && a.get_scalar().imag() == 0.0 && b.get_scalar().imag() == 0.0) {
        auto out = std::make_unique<DenseMatrix<double>>(1, 1, std::string());
        out->set(0, 0, dot_real(a, b));
        return out;
    }
    const DataType da = a.get_data_type(), db = b.get_data_type();
    // Two bool vectors (packed bits, no factor): the count of common set bits, popcount(a & b)
    // over the words in parallel blocks; matmul's int32 (the general 1 x n @ n x 1 bit product
    // transposed the column first: 11.7 ms at n = 2^20).
    if (da == DataType::BIT && db == DataType::BIT && r == DataType::INT32) {
        const auto* va = dynamic_cast<const DenseVector<bool>*>(&a);
        const auto* vb = dynamic_cast<const DenseVector<bool>*>(&b);
        const auto one = std::complex<double>(1.0, 0.0);
        if (va && vb && a.get_scalar() == one && b.get_scalar() == one && a.size() <= uint64_t{INT32_MAX}) {
            const uint64_t n = a.size(), words = n / 64, tail = n % 64;
            const uint64_t* wa = va->data();
            const uint64_t* wb = vb->data();
            constexpr uint64_t kBlock = uint64_t{1} << 12;  // words
            const uint64_t blocks = (words + kBlock - 1) / kBlock;
            std::vector<uint64_t> part(std::max<uint64_t>(blocks, 1), 0);
            ParallelFor(0, blocks, [&](size_t blk) {
                const uint64_t w0 = blk * kBlock, w1 = std::min(words, w0 + kBlock);
                uint64_t c = 0;
                for (uint64_t w = w0; w < w1; ++w) c += static_cast<uint64_t>(std::popcount(wa[w] & wb[w]));
                part[blk] = c;
            });
            uint64_t count = 0;
            for (const uint64_t p : part) count += p;
            if (tail) count += static_cast<uint64_t>(std::popcount(wa[words] & wb[words] & ((uint64_t{1} << tail) - 1)));
            auto out = std::make_unique<DenseMatrix<int32_t>>(1, 1, std::string());
            out->data()[0] = static_cast<int32_t>(count);
            debug_trace::set_last("cpu.dot.bits");
            return out;
        }
    }
    if (is_int_dtype(r) && !(da == DataType::BIT && db == DataType::BIT) && a.size() > 0)
        if (auto out = int_dot(a, b, r)) return out;
    if (r == DataType::COMPLEX_FLOAT64 || r == DataType::COMPLEX_FLOAT32 || r == DataType::COMPLEX_FLOAT16)
        if (auto out = complex_dot(a, b, r)) return out;
    auto row = as_row_matrix(a);
    auto col = as_row_matrix(b);
    col->set_transposed(true);  // n x 1
    return dispatch_matmul(*row, *col);
}

double norm(const VectorBase& v) {
    if (auto p = unit_reduction_proxy(v)) return norm(*p);  // (VectorOps.hpp: the same value)
    // A half / single view's values are rounded, as the matrix norms.
    if (const auto rv = as_row_matrix(v); view_rounds_values(*rv)) return norm(*write_out(*rv));
    return ComputeContext::instance().get_device()->l2_norm(v);
}

double norm(const MatrixBase& m) {
    // A closure C +- C^T: from its value counts (Reductions.cpp), not all n^2 elements.
    if (const auto r = closure_frobenius_norm(m)) return *r;
    const Structure st = m.get_structure();
    const bool diagonal = (st == Structure::DIAGONAL || st == Structure::IDENTITY) && !m.is_subview();
    if (view_rounds_values(m)) {
        // A diagonal or identity's rounded values kept in its class (n values; written out it was
        // n x n: float32 3 D at n = 12000 2 s and 0.5 GB).
        if (diagonal) {
            auto kept = convert(m, m.get_data_type(), Keep::Structure);
            if (kept && is_plain(*kept) && (kept->get_structure() == Structure::DIAGONAL || kept->get_structure() == Structure::IDENTITY))
                return norm(*kept);
        }
        return norm(*write_out(m));
    }
    // A half or bool diagonal / identity: its n values (the device's packed pass takes neither
    // and reads all n^2 elements).
    const DataType dt = m.get_data_type();
    if (diagonal && (dt == DataType::FLOAT16 || dt == DataType::COMPLEX_FLOAT16 || dt == DataType::BIT)) {
        std::vector<std::complex<double>> d(std::min(m.rows(), m.cols()));
        if (read_diagonal(m, d.data())) {
            double q = 0.0;
            for (const auto& z : d) q += std::norm(z);
            debug_trace::set_last("norm.diagonal");
            return std::sqrt(q);
        }
    }
    // An integer diagonal / identity of at most 32 bits under an integer factor below 2**31 (its
    // values fit int64 exactly): its n values (the integer-view pass reads all n^2 elements).
    const std::complex<double> f = m.get_scalar();
    if (diagonal && is_int_dtype(dt) && dt != DataType::INT64 && dt != DataType::UINT64 && f.imag() == 0.0 &&
        f.real() == std::trunc(f.real()) && std::abs(f.real()) < 2147483648.0) {
        std::vector<int64_t> d(std::min(m.rows(), m.cols()));
        if (read_diagonal(m, d.data())) {
            double q = 0.0;
            for (const int64_t x : d) q += static_cast<double>(x) * static_cast<double>(x);
            debug_trace::set_last("norm.diagonal");
            return std::sqrt(q);
        }
    }
    return ComputeContext::instance().get_device()->frobenius_norm(m);
}

// Cross product of two 3-vectors, NumPy's cross: NumPy's multiply dtype (bool raises, as
// NumPy's subtract does); integers by the value bounds (int_plan). float16 / complex32: each
// product is rounded to the dtype, then the difference (NumPy computes every step in the dtype).
std::unique_ptr<VectorBase> cross_product(const VectorBase& a, const VectorBase& b) {
    if (a.size() != 3 || b.size() != 3) throw std::invalid_argument("cross: vectors must have 3 elements");
    const DataType da = a.get_data_type(), db = b.get_data_type();
    const bool mixed = (da == DataType::UINT64 && is_signed_int_dtype(db)) || (db == DataType::UINT64 && is_signed_int_dtype(da));
    const DataType r = mixed ? DataType::INT64 : promotion::resolve(promotion::BinaryOp::ElementwiseMultiply, da, db).result_dtype;
    if (r == DataType::BIT) throw dtype_error("cross: not defined for bool vectors (NumPy's subtract rejects bool)");
    if (const auto plan = int_plan(a, b, r, [](IntRange x, IntRange y) { return range_sub(range_mul(x, y), range_mul(x, y)); })) {
        // Integers: three elements, each exactly in 128 bits (value bounds; no wrapping).
        const auto x = int_values(a), y = int_values(b);
        const bool ua = a.get_data_type() == DataType::UINT64, ub = b.get_data_type() == DataType::UINT64;
        auto out = ObjectFactory::create_matrix(1, 3, plan->dt, Structure::DENSE, "");
        debug_trace::set_last("cpu.cross.int");
        for (int k = 0; k < 3; ++k) {
            const int i1 = (k + 1) % 3, i2 = (k + 2) % 3;
            store_checked(*out, k, int_at(x, ua, i1) * int_at(y, ub, i2) - int_at(x, ua, i2) * int_at(y, ub, i1));
        }
        return as_vector(std::move(out), false);
    }
    const DataType c = r == DataType::FLOAT16 ? DataType::FLOAT32 : r == DataType::COMPLEX_FLOAT16 ? DataType::COMPLEX_FLOAT32 : r;
    auto ra = convert(*as_row_matrix(a), c);
    auto rb = convert(*as_row_matrix(b), c);
    auto out = ObjectFactory::create_matrix(1, 3, c, Structure::DENSE, "");
    debug_trace::set_last("cpu.cross");
    visit_dtype(c, [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>) {
            const T* x = static_cast<const DenseMatrix<T>&>(*ra).data();
            const T* y = static_cast<const DenseMatrix<T>&>(*rb).data();
            T* z = static_cast<DenseMatrix<T>&>(*out).data();
            auto mul = [&](T p, T q) -> T {
                if constexpr (std::is_integral_v<T>) return static_cast<T>(scalar::WrapMultiplies{}(p, q));
                else if (r == DataType::FLOAT16) return static_cast<T>(static_cast<float>(float16_t(p * q)));
                else return p * q;
            };
            auto sub = [](T p, T q) -> T {
                if constexpr (std::is_integral_v<T>) return static_cast<T>(scalar::WrapMinus{}(p, q));
                else return p - q;
            };
            for (int k = 0; k < 3; ++k) {
                const int i1 = (k + 1) % 3, i2 = (k + 2) % 3;
                z[k] = sub(mul(x[i1], y[i2]), mul(x[i2], y[i1]));
            }
        } else if constexpr (std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>) {
            const T* x = static_cast<const DenseMatrix<T>&>(*ra).data();
            const T* y = static_cast<const DenseMatrix<T>&>(*rb).data();
            T* z = static_cast<DenseMatrix<T>&>(*out).data();
            auto mul = [&](T p, T q) -> T {
                if (r != DataType::COMPLEX_FLOAT16) return p * q;
                const T v = p * q;
                return T(static_cast<float>(float16_t(v.real())), static_cast<float>(float16_t(v.imag())));
            };
            for (int k = 0; k < 3; ++k) {
                const int i1 = (k + 1) % 3, i2 = (k + 2) % 3;
                z[k] = mul(x[i1], y[i2]) - mul(x[i2], y[i1]);
            }
        } else {
            throw std::logic_error(std::string("cross: no kernel for ") + dtype_name(c));
        }
    });
    std::unique_ptr<MatrixBase> res = c != r ? convert(*out, r, Keep::Structure) : std::move(out);
    return as_vector(std::move(res), false);
}

}  // namespace pycauset
