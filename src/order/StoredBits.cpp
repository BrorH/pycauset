// Stored bits: StoredBits.hpp.
#include "pycauset/core/ClassQuestions.hpp"
#include "pycauset/core/BitWords.hpp"
#include "pycauset/order/StoredBits.hpp"

#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ReadRoute.hpp"
#include "pycauset/core/StoredRows.hpp"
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
    (void)m.require_mapper();  // closed: ValueError
    s.mapper_ = m.shared_mapper();
    b.base = static_cast<const char*>(s.mapper_->get_data(PYCAUSET_READ));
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

// The bits' stored rows as the stored-rows source sees them (offsets only; core/StoredRows.hpp).
access::Layout rows_of(const BitRows& b, bool file) {
    access::Layout L;
    L.base = b.base, L.rows = b.rows, L.cols = b.cols, L.stride = b.stride, L.offsets = b.offsets;
    L.bytes = b.rows ? b.row_end(b.rows - 1) : 0, L.file = file;
    return L;
}

// Rows [i0, i1) through the source's cursor: pieces of whole rows, at least min_rows of them, then
// as many as fit a scan piece (a dense row's words end at its run, a triangle's rows are packed),
// the next piece read while the caller computes on this one.
class StoredSource final : public RowSource {
public:
    StoredSource(const BitRows& all, const access::Layout& L, const core::ReadRoute& route, uint64_t i0, uint64_t i1,
                 uint64_t min_rows)
        : all_(all),
          rows_(L, io::pieces_by_bytes(L, i0, i1, min_rows, io::kScanPieceBytes, all.triangle() ? 0 : words_of(all.cols) * 8),
                io::Passes::once),
          cursor_(rows_, route) {}

    bool next(BitRows& block, uint64_t& r0, uint64_t& r1) override {
        if (p_ == rows_.pieces()) return false;
        const io::RowPiece q = cursor_.get(p_);
        if (++p_ < rows_.pieces()) cursor_.prefetch(p_);
        block = all_;
        block.base = q.data;
        block.origin = all_.offset(q.r0);
        r0 = q.r0, r1 = q.r1;
        return true;
    }

private:
    const BitRows& all_;
    io::StoredRows rows_;
    io::StoredRows::Cursor cursor_;
    size_t p_ = 0;
};

class StoredPass final : public RowPass {
public:
    StoredPass(const BitRows& all, const MemoryMapper* mapper)
        : all_(all),
          route_(mapper ? core::choose_read_route(*mapper) : core::ReadRoute{all.base, ~uint64_t{0} / 2}),
          layout_(rows_of(all, route_.file_backed)) {}
    std::unique_ptr<RowSource> rows(uint64_t i0, uint64_t i1, uint64_t min_rows) const override {
        return std::make_unique<StoredSource>(all_, layout_, route_, i0, i1, min_rows);
    }
    bool from_memory(uint64_t i0, uint64_t i1) const override {
        return i1 > i0 && route_.explicit_route() && all_.offset(i1 - 1) < route_.resident;
    }
    bool explicit_reads() const override { return route_.explicit_route(); }

private:
    const BitRows& all_;
    core::ReadRoute route_;
    access::Layout layout_;
};

class StoredCursor final : public RowCursor {
public:
    explicit StoredCursor(const BitRows& all) : all_(all) {}
    const uint64_t* words(uint64_t i) override { return all_.words(i); }

private:
    const BitRows& all_;
};

}  // namespace

std::unique_ptr<RowPass> StoredBits::pass() const { return std::make_unique<StoredPass>(all_, mapper_.get()); }
std::unique_ptr<RowCursor> StoredBits::cursor() const { return std::make_unique<StoredCursor>(all_); }

}  // namespace pycauset::order
