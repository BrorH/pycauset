// Edges: Edges.hpp.
#include "pycauset/order/Edges.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/ParallelUtils.hpp"

namespace pycauset::order {

Edges::Edges(uint64_t n, std::vector<uint64_t> ptr, std::vector<uint32_t> cols)
    : ptr_(std::move(ptr)), cols_(std::move(cols)) {
    if (n >= (uint64_t{1} << 32)) throw std::invalid_argument("edges: at most 2^32 - 1 elements");
    if (ptr_.size() != n + 1 || ptr_[0] != 0 || ptr_[n] != cols_.size())
        throw std::invalid_argument("edges: the row offsets do not match the columns");
    for (uint64_t i = 0; i < n; ++i) {
        if (ptr_[i + 1] < ptr_[i]) throw std::invalid_argument("edges: row offsets decrease");
        uint64_t prev = i;
        for (uint64_t k = ptr_[i]; k < ptr_[i + 1]; ++k) {
            const uint64_t j = cols_[k];
            if (j <= prev || j >= n)
                throw std::invalid_argument("edges: row " + std::to_string(i) + " is not strictly increasing in (" +
                                            std::to_string(i) + ", " + std::to_string(n) + ")");
            prev = j;
        }
    }
    offsets_.resize(n);
    uint64_t at = 0;
    for (uint64_t i = 0; i < n; ++i) {
        offsets_[i] = at;
        at += (n - 1 - i + 63) / 64 * 8;
    }
    static const uint64_t kNoRows = 0;
    layout_.rows = layout_.cols = n;
    layout_.offsets = n ? offsets_.data() : &kNoRows;
    lists_.rows = n;
    lists_.ptr = ptr_.data();
    lists_.cols = cols_.data();
}

bool Edges::pair(uint64_t i, uint64_t j) const {
    if (i >= j || j >= rows()) return false;
    const uint32_t* b = cols_.data() + ptr_[i];
    const uint32_t* e = cols_.data() + ptr_[i + 1];
    return std::binary_search(b, e, static_cast<uint32_t>(j));
}

const SparseRows* Edges::sparse_transposed() const {
    std::call_once(transposed_once_, [&] {
        const uint64_t n = rows();
        tptr_.assign(n + 1, 0);
        for (const uint32_t j : cols_) ++tptr_[j + 1];
        for (uint64_t j = 0; j < n; ++j) tptr_[j + 1] += tptr_[j];
        trows_.resize(cols_.size());
        std::vector<uint64_t> at(tptr_.begin(), tptr_.end() - 1);
        for (uint64_t i = 0; i < n; ++i)  // rows in order: each column's list increasing
            for (uint64_t k = ptr_[i]; k < ptr_[i + 1]; ++k) trows_[at[cols_[k]]++] = static_cast<uint32_t>(i);
        transposed_.rows = n;
        transposed_.ptr = tptr_.data();
        transposed_.cols = trows_.data();
    });
    return &transposed_;
}

uint64_t Edges::bytes() const {
    return (ptr_.size() + tptr_.size()) * sizeof(uint64_t) + (cols_.size() + trows_.size()) * sizeof(uint32_t);
}

namespace {

// Row i's bits (columns i + 1 ..) written from its list into `out` (whole words, zeroed first).
inline void expand_row(const SparseRows& s, uint64_t i, uint64_t* out, uint64_t words) {
    std::memset(out, 0, words * 8);
    for (uint64_t k = s.ptr[i]; k < s.ptr[i + 1]; ++k) {
        const uint64_t b = s.cols[k] - i - 1;
        out[b >> 6] |= uint64_t{1} << (b & 63);
    }
}

// Row blocks expanded from the lists into the source's buffer: pieces of whole rows, at least
// min_rows of them, then as many as fit about 4 MB.
class EdgesSource final : public RowSource {
public:
    EdgesSource(const Edges& e, uint64_t i0, uint64_t i1, uint64_t min_rows)
        : e_(e), cur_(i0), end_(i1), min_rows_(std::max<uint64_t>(min_rows, 1)) {}

    bool next(BitRows& block, uint64_t& r0, uint64_t& r1) override {
        if (cur_ >= end_) return false;
        const BitRows& L = e_.layout();
        r0 = cur_;
        r1 = r0 + 1;
        while (r1 < end_ && (r1 - r0 < min_rows_ || L.row_end(r1) - L.offset(r0) <= kPiece)) ++r1;
        const uint64_t o0 = L.offset(r0), words = (L.row_end(r1 - 1) - o0) / 8;
        if (!buf_ || words > cap_) {
            buf_.reset();
            buf_ = std::make_unique<core::PoolScratch<uint64_t>>(std::max<uint64_t>(words, 1));
            cap_ = words;
        }
        uint64_t* out = buf_->get();
        const SparseRows& s = *e_.sparse();
        for (uint64_t i = r0; i < r1; ++i) expand_row(s, i, out + (L.offset(i) - o0) / 8, (L.row_end(i) - L.offset(i)) / 8);
        block = L;
        block.base = reinterpret_cast<const char*>(out);
        block.origin = o0;
        cur_ = r1;
        return true;
    }

private:
    static constexpr uint64_t kPiece = uint64_t{4} << 20;
    const Edges& e_;
    uint64_t cur_, end_, min_rows_;
    std::unique_ptr<core::PoolScratch<uint64_t>> buf_;
    uint64_t cap_ = 0;
};

class EdgesPass final : public RowPass {
public:
    explicit EdgesPass(const Edges& e) : e_(e) {}
    std::unique_ptr<RowSource> rows(uint64_t i0, uint64_t i1, uint64_t min_rows) const override {
        return std::make_unique<EdgesSource>(e_, i0, i1, min_rows);
    }

private:
    const Edges& e_;
};

class EdgesCursor final : public RowCursor {
public:
    explicit EdgesCursor(const Edges& e) : e_(e), row_(std::max<uint64_t>((e.rows() + 63) / 64, 1)) {}
    const uint64_t* words(uint64_t i) override {
        const BitRows& L = e_.layout();
        expand_row(*e_.sparse(), i, row_.get(), (L.row_end(i) - L.offset(i)) / 8);
        return row_.get();
    }

private:
    const Edges& e_;
    core::PoolScratch<uint64_t> row_;
};

}  // namespace

std::unique_ptr<RowPass> Edges::pass() const { return std::make_unique<EdgesPass>(*this); }
std::unique_ptr<RowCursor> Edges::cursor() const { return std::make_unique<EdgesCursor>(*this); }

EdgesBuilder::EdgesBuilder(uint64_t n) : n_(n) {}

void EdgesBuilder::add(Range&& r) {
    std::lock_guard<std::mutex> lock(mu_);
    ranges_.push_back(std::move(r));
}

std::shared_ptr<const Edges> EdgesBuilder::finish() {
    std::sort(ranges_.begin(), ranges_.end(), [](const Range& a, const Range& b) { return a.i0 < b.i0; });
    std::vector<uint64_t> ptr(n_ + 1, 0);
    uint64_t total = 0;
    for (const Range& r : ranges_) total += r.cols.size();
    std::vector<uint32_t> cols;
    cols.reserve(total);
    uint64_t next = 0;
    for (const Range& r : ranges_) {
        if (r.i0 != next) throw std::logic_error("edges builder: ranges do not cover the rows in order");
        for (uint64_t k = 0; k < r.counts.size(); ++k) ptr[r.i0 + k + 1] = r.counts[k];
        next = r.i0 + r.counts.size();
        cols.insert(cols.end(), r.cols.begin(), r.cols.end());
    }
    if (next != n_) throw std::logic_error("edges builder: ranges do not cover the rows");
    for (uint64_t i = 0; i < n_; ++i) ptr[i + 1] += ptr[i];
    ranges_.clear();
    return std::make_shared<const Edges>(n_, std::move(ptr), std::move(cols));
}

}  // namespace pycauset::order
