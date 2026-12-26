// The closure family (documentation/internals/Order Layer.md, "Families"): the transitive closure
// of a strict upper triangle of direct relations, as stored bits (Families.hpp). One kernel, fed
// by two sources of direct successors: a relation's rows (poset lists, grid covers, a relabelled
// order) and transitive percolation's pair draws, made as the walk asks for them.
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "pycauset/core/WorkCount.hpp"
#include "pycauset/core/BufferPool.hpp"
#include "pycauset/core/LongRun.hpp"
#include "pycauset/core/ParallelUtils.hpp"
#include "pycauset/core/Stored.hpp"
#include "pycauset/matrix/TriangularBitMatrix.hpp"
#include "pycauset/order/Families.hpp"

namespace pycauset::order {

namespace {

struct core_stop {};  // a waiting thread leaves: another thread threw

// Row i's closure, back to front: rows j > i are final when row i is made. Row i is its direct
// successors j and their rows, taken in increasing j, skipping a j already in the row: such a j
// was reached through a smaller successor k (k < j, j in row k), whose row holds row j already.
// The ORs made are then the links of i (and the direct relations that are links), so the cost is
// about links x n / 64 words, where ORing every direct successor's row costs relations x n / 64.
//
// `direct(i, acc, nb, visit)` calls visit(j) for every direct successor j of i that is not set in
// acc when the walk reaches it, in increasing j; acc is row i so far (bit b: column i + 1 + b,
// nb bits), and visit(j) sets bit j and ORs row j in (columns above j only, so a walk going up
// sees it). `make_direct()` gives each thread its own `direct`.
//
// Rows are claimed from the back by every thread in turn, and a row waits for the rows it ORs in
// (claimed earlier, by threads that are running: no thread waits on an unclaimed row, so the
// waits end). Each row is a function of the rows above it: the bits never depend on the schedule.
template <class MakeDirect>
std::unique_ptr<TriangularMatrix<bool>> close_rows(uint64_t n, const MakeDirect& make_direct) {
    // (The caller's plan, family_plan: the result's place and its disk-room check.)
    auto out = std::make_unique<TriangularMatrix<bool>>(n, "");
    if (n < 2) return out;
    // Through the result's sink, each row once (rows in any order: explicit past the memory), row j
    // read back once done[j] (RangeWriter::read: from its stripe while held, else the mapping).
    io::Stored res(*out, true, /*scattered=*/false, /*read_back=*/true);
    io::Bits rows = res.bits();
    std::unique_ptr<std::atomic<bool>[]> done(new std::atomic<bool>[n]);
    for (uint64_t k = 0; k < n; ++k) done[k].store(k == n - 1, std::memory_order_relaxed);  // row n - 1: no bits
    std::atomic<uint64_t> next{n - 1};  // rows below it are unclaimed
    std::atomic<bool> failed{false};    // a thread threw: the others stop waiting
    const std::atomic<bool>* stop = core::stop_flag();
    const size_t threads = std::max<size_t>(ThreadPool::get_num_threads(), 1);
    ParallelBlocks(threads, kParallelBlocksWork + n * n / 64 / threads, [&](size_t, size_t) {
        core::PoolScratch<uint64_t> scratch((n + 63) / 64 + 1), back((n + 63) / 64);
        uint64_t* acc = scratch.get();
        try {
            auto direct = make_direct();
            for (uint64_t i; (i = next.load(std::memory_order_relaxed)) > 0;) {
                if (!next.compare_exchange_weak(i, i - 1, std::memory_order_relaxed)) continue;
                i -= 1;
                if ((i & 255) == 0) core::throw_if_stopped(stop);
                const uint64_t nb = n - 1 - i, nw = (nb + 63) / 64;
                std::fill(acc, acc + nw + 1, uint64_t{0});
                direct(i, static_cast<const uint64_t*>(acc), nb, [&](uint64_t j) {
                    const uint64_t s = j - i - 1;  // bit of column j in row i
                    acc[s >> 6] |= uint64_t{1} << (s & 63);
                    const uint64_t jb = n - 1 - j;
                    if (jb == 0) return;
                    while (!done[j].load(std::memory_order_acquire)) {
                        if (failed.load(std::memory_order_relaxed)) throw core_stop{};
                        std::this_thread::yield();
                    }
                    // Row j's bit b is column j + 1 + b, bit b + s + 1 of row i.
                    const uint64_t* rj = rows.row(j, back.get());
                    const uint64_t t = s + 1, tw = t >> 6, th = t & 63, jw = (jb + 63) / 64;
                    const uint64_t last = (jb & 63) ? (uint64_t{1} << (jb & 63)) - 1 : ~uint64_t{0};
                    for (uint64_t p = 0; p < jw; ++p) {
                        const uint64_t w = p + 1 == jw ? rj[p] & last : rj[p];
                        acc[tw + p] |= w << th;
                        if (th != 0) acc[tw + p + 1] |= w >> (64 - th);
                    }
                });
                uint64_t* o = rows.get(i, 0, nw);
                std::memcpy(o, acc, nw * 8);
                rows.put(o, i, 0, nw);
                done[i].store(true, std::memory_order_release);
            }
        } catch (const core_stop&) {
            return;  // another thread's error is the one raised
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            throw;
        }
    });
    res.finish();
    return out;
}

// Bits [0, nb) of a row: the mask of word q.
inline uint64_t word_mask(uint64_t q, uint64_t nb) {
    const uint64_t rem = nb - q * 64;
    return rem < 64 ? (uint64_t{1} << rem) - 1 : ~uint64_t{0};
}

// SplitMix64's output function (Steele, Lea, Flood 2014).
inline uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
constexpr uint64_t kGamma = 0x9e3779b97f4a7c15ULL;

}  // namespace

std::unique_ptr<TriangularMatrix<bool>> closure(const Relation& m) {
    const BitRows& L = m.layout();
    if (!L.triangle() || L.diag || L.rows != L.cols)
        throw std::logic_error("closure: a strict upper triangle (natural labelling) only");
    const core::Plan plan = family_plan("closure", m, triangle_bytes(L.rows));
    work::add(double(L.stored()), work::Route::order);  // (a pair each: core/WorkCount.hpp)
    return close_rows(L.rows, [&m] {
        std::shared_ptr<RowCursor> cur = m.cursor();  // one per thread
        return [cur](uint64_t i, const uint64_t* acc, uint64_t nb, auto&& visit) {
            const uint64_t* row = cur->words(i);
            // visit(j) sets acc only at and above j: every direct bit up to j is then in acc.
            for (uint64_t q = 0; q * 64 < nb; ++q)
                for (uint64_t x = row[q] & ~acc[q] & word_mask(q, nb); x; x = row[q] & ~acc[q] & word_mask(q, nb))
                    visit(i + 1 + q * 64 + static_cast<uint64_t>(std::countr_zero(x)));
        };
    });
}

std::unique_ptr<TriangularMatrix<bool>> percolation(uint64_t n, double p, uint64_t key) {
    if (!(p >= 0.0 && p <= 1.0)) throw std::invalid_argument("percolation: p must be in [0, 1]");
    const core::Plan plan = family_plan("percolation", triangle_bytes(n));
    work::add(double(n) * double(n > 0 ? n - 1 : 0) / 2, work::Route::order);  // (a pair each: core/WorkCount.hpp)
    // Pair (i, j) is direct when draw < threshold: probability threshold / 2^64 (p exactly when
    // p >= 2^-11, else p rounded down to a multiple of 2^-64), integer arithmetic only, so a seed
    // gives the same set on every machine. p = 1 relates every pair.
    const bool every = p >= 1.0;
    const uint64_t threshold = every ? 0 : static_cast<uint64_t>(std::ldexp(p, 64));
    // Row i's draws: the SplitMix64 stream seeded with a hash of (key, i), output j - i for the
    // pair (i, j). Counter-based, so a pair's draw does not depend on which pairs the walk skipped
    // (those already reached: their draws cannot change the closure).
    const auto draws = [every, threshold, key](uint64_t i, const uint64_t* acc, uint64_t nb, auto&& visit) {
        const uint64_t row_seed = mix(key + (i + 1) * kGamma);
        for (uint64_t q = 0; q * 64 < nb; ++q) {
            // The draws of the bits not reached when the word starts (a visit reaches only bits
            // above its own: a hit it reaches is skipped, its draw unused).
            uint64_t hits = ~acc[q] & word_mask(q, nb);
            if (!every) {
                uint64_t drawn = 0;
                for (uint64_t x = hits; x; x &= x - 1) {
                    const uint64_t b = static_cast<uint64_t>(std::countr_zero(x));
                    drawn |= static_cast<uint64_t>(mix(row_seed + (q * 64 + b + 1) * kGamma) < threshold) << b;
                }
                hits = drawn;
            }
            for (uint64_t x = hits & ~acc[q]; x; x = hits & ~acc[q])
                visit(i + 1 + q * 64 + static_cast<uint64_t>(std::countr_zero(x)));
        }
    };
    return close_rows(n, [&draws] { return draws; });
}

}  // namespace pycauset::order
