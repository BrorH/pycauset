// The materialise family (documentation/internals/Order Layer.md, "Families"): a relation written
// out as stored bits (Families.hpp).
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/Stored.hpp"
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
    const core::Plan plan = family_plan("materialise", m, triangle_bytes(n));
    auto out = std::make_unique<TriangularMatrix<bool>>(n, "");
    if (n < 2) return out;
    const uint64_t total = L.row_end(n - 1), parts = std::min<uint64_t>(n, 256);
    std::vector<uint64_t> cut{0};
    for (uint64_t i = 0, k = 1; i < n && k < parts; ++i)
        if (L.row_end(i) * parts >= total * k) {
            cut.push_back(i + 1);
            while (k < parts && L.row_end(i) * parts >= total * k) ++k;
        }
    if (cut.back() != n) cut.push_back(n);
    // Through the result's stored-data object (core/Stored.hpp): whole rows, each byte once
    // (explicit writes past the memory; else the mapping's, on the dirty-data budget).
    io::Stored res(*out, true);
    const std::unique_ptr<RowPass> pass = m.pass();
    ParallelFor(0, cut.size() - 1, [&](size_t p) {
        const std::unique_ptr<RowSource> src = pass->rows(cut[p], cut[p + 1], 1);
        BitRows blk;
        uint64_t r0 = 0, r1 = 0;
        while (src->next(blk, r0, r1)) {
            const uint64_t bytes = L.row_end(r1 - 1) - L.offset(r0);
            if (!bytes) continue;
            const io::Span o = res.write({r0, r1});
            std::memcpy(o.p, blk.words(r0), bytes);  // whole rows, contiguous
            std::memset(o.p + bytes, 0, static_cast<size_t>(o.bytes - bytes));  // (the storage's tail past the last row)
            res.done(o);
        }
    });
    res.finish();
    return out;
}

}  // namespace pycauset::order
