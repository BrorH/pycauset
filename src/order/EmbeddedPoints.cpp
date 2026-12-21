// Embedded points: EmbeddedPoints.hpp.
#include "pycauset/order/EmbeddedPoints.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "pycauset/causet/Spacetime.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ParallelUtils.hpp"

namespace pycauset::order {

EmbeddedPoints::EmbeddedPoints(std::shared_ptr<const CausalSpacetime> space, std::vector<double> coords, uint64_t n,
                               bool use_chart)
    : space_(std::move(space)), coords_(std::move(coords)) {
    if (!space_) throw std::invalid_argument("embedded points: no space");
    const uint64_t d = static_cast<uint64_t>(space_->dimension());
    if (coords_.size() != n * d)
        throw std::invalid_argument("embedded points: " + std::to_string(coords_.size()) + " coordinates for " +
                                    std::to_string(n) + " points of dimension " + std::to_string(d));
    for (uint64_t k = 1; k < n; ++k)
        if (!(coords_[k] >= coords_[k - 1]))
            throw std::invalid_argument("embedded points: not in natural labelling (time decreases from point " +
                                        std::to_string(k - 1) + " to " + std::to_string(k) + ")");
    // The strict upper triangle in TriangularMatrix's layout: row i holds n - 1 - i bits, whole words.
    offsets_.resize(n);
    uint64_t at = 0;
    for (uint64_t i = 0; i < n; ++i) {
        offsets_[i] = at;
        at += (n - 1 - i + 63) / 64 * 8;
    }
    static const uint64_t kNoRows = 0;  // an empty triangle is still a triangle (offsets set)
    layout_.rows = layout_.cols = n;
    layout_.offsets = n ? offsets_.data() : &kNoRows;
    auto chart = std::make_unique<DominanceChart>();
    chart->a.resize(n);
    chart->b.resize(n);
    if (use_chart && space_->dominance_chart(coords_.data(), n, chart->a.data(), chart->b.data(), chart->delta)) {
        chart->build();
        chart_ = std::move(chart);
    }
}

bool EmbeddedPoints::pair(uint64_t i, uint64_t j) const {
    const uint64_t n = rows();
    if (i >= j || j >= n) return false;
    const int d = space_->dimension();
    std::vector<double> u(d), v(d);
    for (int c = 0; c < d; ++c) {
        u[c] = coords_[c * n + i];
        v[c] = coords_[c * n + j];
    }
    return space_->causality(u, v);
}

namespace {

// Row blocks of rows [i0, i1), made by the row test into the source's buffer: pieces of whole
// rows, at least min_rows of them, then as many as fit about 4 MB. The rows of a piece are tested
// in parallel when the source runs on the calling thread (ParallelFor runs inline on a pool
// worker: there the family's own loop is the parallel one).
class PointsSource final : public RowSource {
public:
    PointsSource(const EmbeddedPoints& p, uint64_t i0, uint64_t i1, uint64_t min_rows)
        : p_(p), cur_(i0), end_(i1), min_rows_(std::max<uint64_t>(min_rows, 1)) {}

    bool next(BitRows& block, uint64_t& r0, uint64_t& r1) override {
        if (cur_ >= end_) return false;
        const BitRows& L = p_.layout();
        r0 = cur_;
        r1 = r0 + 1;
        while (r1 < end_ && (r1 - r0 < min_rows_ || L.row_end(r1) - L.offset(r0) <= kPiece)) ++r1;
        const uint64_t o0 = L.offset(r0), words = (L.row_end(r1 - 1) - o0) / 8;
        if (!buf_ || words > cap_) {  // (a piece of empty rows still gets a buffer)
            buf_.reset();
            buf_ = std::make_unique<core::PoolScratch<uint64_t>>(words);
            cap_ = words;
        }
        uint64_t* out = buf_->get();
        const uint64_t n = L.rows;
        const double* x = p_.coords();
        const CausalSpacetime& s = p_.space();
        ParallelFor(r0, r1, [&](size_t i) { s.row_test(x, n, i, i + 1, n, false, out + (L.offset(i) - o0) / 8); });
        block = L;
        block.base = reinterpret_cast<const char*>(out);
        block.origin = o0;
        cur_ = r1;
        return true;
    }

private:
    static constexpr uint64_t kPiece = uint64_t{4} << 20;
    const EmbeddedPoints& p_;
    uint64_t cur_, end_, min_rows_;
    std::unique_ptr<core::PoolScratch<uint64_t>> buf_;
    uint64_t cap_ = 0;
};

class PointsPass final : public RowPass {
public:
    explicit PointsPass(const EmbeddedPoints& p) : p_(p) {}
    std::unique_ptr<RowSource> rows(uint64_t i0, uint64_t i1, uint64_t min_rows) const override {
        return std::make_unique<PointsSource>(p_, i0, i1, min_rows);
    }

private:
    const EmbeddedPoints& p_;
};

// One row at a time, tested into the cursor's buffer (a row costs n pair tests each time).
class PointsCursor final : public RowCursor {
public:
    explicit PointsCursor(const EmbeddedPoints& p) : p_(p), row_(std::max<uint64_t>((p.rows() + 63) / 64, 1)) {}
    const uint64_t* words(uint64_t i) override {
        const uint64_t n = p_.rows();
        p_.space().row_test(p_.coords(), n, i, i + 1, n, false, row_.get());
        return row_.get();
    }

private:
    const EmbeddedPoints& p_;
    core::PoolScratch<uint64_t> row_;
};

// The listed points copied coordinate-major (stride: the capacity), for the space's any_precedes.
class PointsProbe final : public PairProbe {
public:
    explicit PointsProbe(const EmbeddedPoints& p)
        : p_(p), d_(static_cast<uint64_t>(p.space().dimension())), v_(d_) {
        grow(64);
    }
    void clear() override { size_ = 0; }
    uint64_t size() const override { return size_; }
    void add(uint64_t k) override {
        if (size_ == cap_) grow(2 * cap_);
        const uint64_t n = p_.rows();
        double* x = buf_->get();
        for (uint64_t c = 0; c < d_; ++c) x[c * cap_ + size_] = p_.coords()[c * n + k];
        ++size_;
    }
    bool any_precedes(uint64_t p0, uint64_t p1, uint64_t j) override {
        const uint64_t n = p_.rows();
        for (uint64_t c = 0; c < d_; ++c) v_[c] = p_.coords()[c * n + j];
        return p_.space().any_precedes(buf_->get(), cap_, p0, p1, v_.data());
    }

private:
    void grow(uint64_t cap) {
        auto next = std::make_unique<core::PoolScratch<double>>(d_ * cap);
        if (buf_)
            for (uint64_t c = 0; c < d_; ++c)
                std::copy(buf_->get() + c * cap_, buf_->get() + c * cap_ + size_, next->get() + c * cap);
        buf_ = std::move(next);
        cap_ = cap;
    }
    const EmbeddedPoints& p_;
    uint64_t d_, cap_ = 0, size_ = 0;
    std::vector<double> v_;
    std::unique_ptr<core::PoolScratch<double>> buf_;
};

}  // namespace

std::unique_ptr<PairProbe> EmbeddedPoints::probe() const { return std::make_unique<PointsProbe>(*this); }
std::unique_ptr<RowPass> EmbeddedPoints::pass() const { return std::make_unique<PointsPass>(*this); }
std::unique_ptr<RowCursor> EmbeddedPoints::cursor() const { return std::make_unique<PointsCursor>(*this); }

}  // namespace pycauset::order
