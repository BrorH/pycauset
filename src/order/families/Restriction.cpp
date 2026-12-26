// The restriction family (documentation/internals/Order Layer.md, "Families"): the sub-order on a
// subset of the elements, as stored bits (Families.hpp). Points restrict as points (the subset of
// the points: CausalSet.restrict), so this is the route of every other representation.
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycauset/core/WorkCount.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/order/Families.hpp"
#include "pycauset/math/RawRows.hpp"

namespace pycauset::order {

// Output row a is row idx[a] of the relation read at the columns idx[b], b > a: m rows and
// m^2 / 2 bit reads, rows in parallel (each writes its own row). The chosen rows only (ChosenRows:
// out of core, ranges of the pass around them; else one row on demand).
std::unique_ptr<TriangularMatrix<bool>> restriction(const Relation& r, const std::vector<uint64_t>& idx) {
    const BitRows& L = r.layout();
    if (!L.triangle() || L.diag || L.rows != L.cols)
        throw std::logic_error("restriction: a strict upper triangle (natural labelling) only");
    const uint64_t n = L.rows, m = idx.size();
    for (uint64_t a = 0; a < m; ++a)
        if (idx[a] >= n || (a && idx[a] <= idx[a - 1]))
            throw std::invalid_argument("restriction: the elements must be increasing and below " + std::to_string(n));
    const core::Plan plan = family_plan("restriction", r, triangle_bytes(m));
    work::add(double(m) * double(m > 0 ? m - 1 : 0) / 2, work::Route::order);  // (a pair each: core/WorkCount.hpp)
    auto out = std::make_unique<TriangularMatrix<bool>>(m, "");
    if (m < 2) return out;
    // Through the result's stored-data object (core/Stored.hpp): each row whole, once (explicit
    // writes past the memory; else the mapping's, on the dirty-data budget).
    io::Stored res(*out, true);
    const std::unique_ptr<RowPass> pass = r.pass();  // on the calling thread (stored bits: the read route)
    ParallelForRange(0, m, [&](size_t a0, size_t a1) {
        ChosenRows chosen(r, *pass, idx.data() + a0, a1 - a0);
        for (size_t a = a0; a < a1; ++a) {
            const io::Span row = res.write({a, a + 1});
            std::memset(row.p, 0, static_cast<size_t>(row.bytes));
            if (a + 1 < m) {
                const uint64_t i = idx[a];
                const uint64_t* w = chosen.words(a - a0);
                auto* o = reinterpret_cast<uint64_t*>(row.p);
                for (uint64_t b = a + 1; b < m; ++b) {
                    const uint64_t bit = idx[b] - i - 1;
                    if ((w[bit >> 6] >> (bit & 63)) & 1) o[(b - a - 1) >> 6] |= uint64_t{1} << ((b - a - 1) & 63);
                }
            }
            res.done(row);
        }
    }, 16);
    res.finish();
    return out;
}

void line(const Relation& r, uint64_t i, bool column, bool* y) {
    const uint64_t n = r.rows(), len = column ? i : n - i - 1;
    work::add(double(len), work::Route::order);  // (a pair each: core/WorkCount.hpp)
    std::fill(y, y + n, false);
    if (column) {
        for (uint64_t k = 0; k < len; ++k) y[k] = r.pair(k, i);
    } else if (len) {
        const auto cur = r.cursor();
        const uint64_t* w = cur->words(i);
        unpack_bits(w, 0, len, y + i + 1);
    }
}

}  // namespace pycauset::order
