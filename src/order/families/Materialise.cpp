// The materialise family (documentation/internals/Order Layer.md, "Families"): a relation written
// out as stored bits (Families.hpp).
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/WriteBehind.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/order/Families.hpp"

namespace pycauset::order {

// The output has the layout of the relation's row blocks (TriangularMatrix's: row i at its byte
// offset, whole words), so each row is one copy. Ranges of about equal bytes, ~16 per thread.
std::unique_ptr<TriangularMatrix<bool>> materialise(const Relation& m) {
    const BitRows& L = m.layout();
    if (!L.triangle() || L.diag || L.rows != L.cols)
        throw std::logic_error("materialise: a strict upper triangle (natural labelling) only");
    const uint64_t n = L.rows;
    auto out = std::make_unique<TriangularMatrix<bool>>(n, "");
    if (n < 2) return out;
    for (uint64_t i = 0; i < n; ++i)
        if (out->get_row_offset(i) != L.offset(i)) throw std::logic_error("materialise: the row layouts differ");
    char* obase = static_cast<char*>(out->require_mapper()->get_data());
    const uint64_t total = L.row_end(n - 1), parts = std::min<uint64_t>(n, 256);
    std::vector<uint64_t> cut{0};
    for (uint64_t i = 0, k = 1; i < n && k < parts; ++i)
        if (L.row_end(i) * parts >= total * k) {
            cut.push_back(i + 1);
            while (k < parts && L.row_end(i) * parts >= total * k) ++k;
        }
    if (cut.back() != n) cut.push_back(n);
    // Into a file: each block's bytes are reported to the write-behind's dirty-data budget, so
    // unwritten rows stay at a few seconds of the disk's writing however many threads write.
    const bool to_file = core::write_behind_tracks(obase);
    const std::unique_ptr<RowPass> pass = m.pass();
    ParallelFor(0, cut.size() - 1, [&](size_t p) {
        const std::unique_ptr<RowSource> src = pass->rows(cut[p], cut[p + 1], 1);
        BitRows blk;
        uint64_t r0 = 0, r1 = 0;
        while (src->next(blk, r0, r1)) {
            const uint64_t o0 = L.offset(r0), bytes = L.row_end(r1 - 1) - o0;
            if (!bytes) continue;
            std::memcpy(obase + o0, blk.words(r0), bytes);  // whole rows, contiguous
            if (to_file) core::write_behind_account(obase + o0, bytes);
        }
    });
    return out;
}

}  // namespace pycauset::order
