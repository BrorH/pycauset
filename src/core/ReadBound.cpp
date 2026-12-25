#include "pycauset/core/ReadBound.hpp"

#include <algorithm>

#include "pycauset/core/Operators.hpp"

namespace pycauset::ops {
namespace {

double ceil_div(uint64_t a, uint64_t b) { return b == 0 ? 0.0 : static_cast<double>((a + b - 1) / b); }

double total(std::span<const uint64_t> s) {
    double t = 0;
    for (uint64_t b : s) t += static_cast<double>(b);
    return t;
}

// The page a write in `groups` column groups dirties at each group's edge, in every row of the result.
double edges(const Sizes& s, double groups) {
    return groups > 1 ? groups * static_cast<double>(s.result_rows) * static_cast<double>(kPage) : 0.0;
}

// Once: every operand read once (through the cheapest exact form its value has: then at most its
// stored bytes), the result written once, nothing read back, no temporary on the device. A factor
// under Once is a temporary and stays in memory: it adds nothing.
Bound once(const Sizes& s) { return {total(s.operands), static_cast<double>(s.result)}; }

// Product, C = A B (one operand: A @ A, the same storage both sides). While one of the three fits in
// the room it is held and the other two stream past it once. Past that, the smallest is held a
// room-sized part at a time, k = ceil(smallest / room) parts, and one of the other two is swept once
// per part while the third streams once: parts of A's rows sweep B and give C's rows once; parts of
// B's columns sweep A and give C's columns once (a write in k column groups); parts of C sweep
// whichever of A and B is smaller (rows of C sweep B, columns sweep A). The result is never swept:
// a route that reads its partial sums back is past the bound. Operands past the first two are read once.
Bound product(const Sizes& s, uint64_t room) {
    if (s.operands.empty()) return once(s);
    const uint64_t a = s.operands[0], b = s.operands.size() > 1 ? s.operands[1] : a;
    const bool same = s.operands.size() == 1;
    const double rest = s.operands.size() > 2 ? total(s.operands.subspan(2)) : 0.0;
    const uint64_t c = s.result, smallest = std::min({a, b, c});
    if (smallest <= room) return {(same ? a : static_cast<double>(a) + b) + rest, static_cast<double>(c)};
    const double k = ceil_div(smallest, room);
    if (same) return {k * a + rest, static_cast<double>(c) + edges(s, k)};
    if (smallest == a) return {a + k * b + rest, static_cast<double>(c)};
    if (smallest == b) return {k * a + b + rest, static_cast<double>(c) + edges(s, k)};
    return {static_cast<double>(std::max(a, b)) + k * std::min(a, b) + rest, static_cast<double>(c)};
}

// Factor: the operands once, the result once. The factor never touches the device while it fits in
// the room (what it is applied to then goes by groups of the room beside it). Past it, it is made a room-sized slab at a time, k = ceil(factor / room) slabs: each
// slab is written once and reads the slabs left of it once ((k - 1) / 2 sweeps in all) and itself
// once, and the interchanges are applied to the left part once at the end (a read and a write); then
// it is read once per room-sized group of what it is applied to, ceil(applied / room) groups, whose
// result is written once in that many column groups.
Bound factor(const Sizes& s, uint64_t room) {
    Bound b = once(s);
    if (s.factor <= room) {
        // Kept: nothing of the factor on the device; what it is applied to goes in groups of what
        // the room holds beside it, each group's result columns written once (their edge pages).
        b.write += edges(s, ceil_div(s.applied, std::max<uint64_t>(room - s.factor, 1)));
        return b;
    }
    const double f = static_cast<double>(s.factor), k = ceil_div(s.factor, room), g = ceil_div(s.applied, room);
    b.read += f * ((k - 1) / 2 + 1 + 1 + g);
    b.write += 2 * f + edges(s, g);
    return b;
}

// Iterative: the operator read once while it fits in the room (it stays resident for every
// application); past it, one sweep per block of applications (blocks: the ledger's count, or the
// plan's forecast). Other operands and the result once.
Bound iterative(const Sizes& s, uint64_t room) {
    Bound b = once(s);
    if (s.operands.empty() || s.operands[0] <= room || s.blocks <= 1) return b;
    b.read += static_cast<double>(s.blocks - 1) * static_cast<double>(s.operands[0]);
    return b;
}

}  // namespace

Bound bound(uint8_t reads, const Sizes& sizes, uint64_t room) {
    // What may be held: the room less the work beside it (at least a byte: a held part of nothing).
    room = room > sizes.work ? room - sizes.work : 1;
    Bound b = once(sizes);
    auto widen = [&](Bound c) { b.read = std::max(b.read, c.read), b.write = std::max(b.write, c.write); };
    if (reads & Product) widen(product(sizes, room));
    if (reads & Factor) widen(factor(sizes, room));
    if (reads & Iterative) widen(iterative(sizes, room));
    return b;
}

}  // namespace pycauset::ops
