// Stored bits: StoredBits.hpp.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/order/StoredBits.hpp"

#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/RangeReader.hpp"
#include "pycauset/math/Access.hpp"
#include "pycauset/matrix/DenseBitMatrix.hpp"
#include "pycauset/matrix/MatrixBase.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"

namespace pycauset::order {

std::optional<StoredBits> StoredBits::of(const MatrixBase& m) {
    StoredBits s;
    BitRows& b = s.all_;
    b.rows = m.base_rows();
    b.cols = m.base_cols();
    if (auto* t = cls::bit_triangle(m)) {
        static const uint64_t kNoRows = 0;  // an empty triangle is still a triangle (offsets set)
        const uint64_t* rows = access::packed_layout(*t, 0, nullptr, 0, false).offsets;  // (no data: pending stays pending)
        b.offsets = t->base_rows() ? rows : &kNoRows;
        b.diag = t->has_diagonal();
    } else if (auto* d = cls::dense_bits(m)) {
        b.stride = d->stride_bytes();
    } else {
        return std::nullopt;
    }
    s.mapper_ = m.require_mapper();
    b.base = static_cast<const char*>(s.mapper_->get_data());
    s.layout_ = b;
    s.layout_.base = nullptr;
    return s;
}

bool StoredBits::pair(uint64_t i, uint64_t j) const {
    const uint64_t f = all_.first(i);
    if (j < f || j - f >= all_.nbits(i)) return false;
    return (all_.words(i)[(j - f) / 64] >> ((j - f) % 64)) & 1;
}

namespace {

class StoredSource final : public RowSource {
public:
    StoredSource(const BitRows& all, const core::ReadRoute& route, uint64_t i0, uint64_t i1, uint64_t min_rows)
        : all_(all), reader_(route), cur_(i0), end_(i1), min_rows_(min_rows < 1 ? 1 : min_rows) {}

    bool next(BitRows& block, uint64_t& r0, uint64_t& r1) override {
        if (cur_ >= end_) return false;
        r0 = cur_;
        r1 = end_of(r0);
        const uint64_t o0 = all_.offset(r0);
        block = all_;
        block.base = reader_.get(o0, all_.row_end(r1 - 1) - o0);
        block.origin = o0;
        if (r1 < end_) {  // the next piece read while the caller computes on this one
            const uint64_t r2 = end_of(r1);
            reader_.prefetch(all_.offset(r1), all_.row_end(r2 - 1) - all_.offset(r1));
        }
        cur_ = r1;
        return true;
    }

private:
    static constexpr uint64_t kPiece = uint64_t{4} << 20;
    // A piece from row r0: whole rows, at least min_rows of them, then as many as fit kPiece.
    uint64_t end_of(uint64_t r0) const {
        uint64_t r1 = r0 + 1;
        while (r1 < end_ && (r1 - r0 < min_rows_ || all_.row_end(r1) - all_.offset(r0) <= kPiece)) ++r1;
        return r1;
    }
    const BitRows& all_;
    core::RangeReader reader_;
    uint64_t cur_, end_, min_rows_;
};

class StoredPass final : public RowPass {
public:
    StoredPass(const BitRows& all, const MemoryMapper* mapper)
        : all_(all),
          route_(mapper ? core::choose_read_route(*mapper) : core::ReadRoute{all.base, ~uint64_t{0} / 2}) {}
    std::unique_ptr<RowSource> rows(uint64_t i0, uint64_t i1, uint64_t min_rows) const override {
        return std::make_unique<StoredSource>(all_, route_, i0, i1, min_rows);
    }
    bool from_memory(uint64_t i0, uint64_t i1) const override {
        return i1 > i0 && route_.explicit_route() && all_.offset(i1 - 1) < route_.resident;
    }

private:
    const BitRows& all_;
    core::ReadRoute route_;
};

class StoredCursor final : public RowCursor {
public:
    explicit StoredCursor(const BitRows& all) : all_(all) {}
    const uint64_t* words(uint64_t i) override { return all_.words(i); }

private:
    const BitRows& all_;
};

}  // namespace

std::unique_ptr<RowPass> StoredBits::pass() const { return std::make_unique<StoredPass>(all_, mapper_); }
std::unique_ptr<RowCursor> StoredBits::cursor() const { return std::make_unique<StoredCursor>(all_); }

}  // namespace pycauset::order
