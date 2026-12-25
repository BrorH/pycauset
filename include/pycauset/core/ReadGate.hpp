#pragma once
// The read gate (documentation/dev/design/ACCESS_PLANNER.md §2): how many times an operation reads
// its operands' storage, measured in RAM, as if only a small part of it fitted in memory.
//
// start() takes every page of the given storage regions away (no access), and a fault on one of
// them gives that page back and counts a read. Only a `window` share of them is given back at a time: the
// oldest one is taken away again when a new one is given back (first in, first out, as a page
// cache under pressure evicts). So an operation that reads its storage in stored order (rows,
// stored-row runs, mirror tiles a band at a time) faults each page about once, and one that walks
// the storage across its stored order (a column of a row-major storage, a logical row of a
// transposed or packed one) faults the same pages again for every line: its reads are the
// out-of-core passes it would make past the memory (bug catalog 470, 494, 569, 581, 588, 593, 601,
// 602), found at 64 MB in RAM instead of a balloon run at 17 GB.
//
// Test and measurement only (tests/atlas/reads.py). Linux and Windows; elsewhere supported() is false.
// One gate at a time; regions are RAM (heap or anonymous) storage, readable and writable.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pycauset::core::read_gate {

struct Region {
    const void* begin;
    size_t bytes;
};

struct Counts {
    uint64_t stored_pages = 0;   // pages under the gate (whole pages inside the regions)
    uint64_t faults = 0;         // pages read (given back), first reads included
    uint64_t distinct = 0;       // pages read at least once
    uint64_t jumps = 0;          // reads not of the page after the previous read (a run's start)
    bool capped = false;         // faults reached the cap: the gate stopped counting there
    // The most passes over its operands any plan made while the gate ran declared (core::Plan: the
    // route it picked, at the work it granted: Route::passes / passes_at); 0 when none was made.
    // A routine whose reads (faults / stored_pages) exceed it decides its passes itself, outside
    // the plan (tests/engine/test_declared_passes.py fails on it).
    double declared = 0;
    std::vector<uint64_t> per_region;  // faults per region given to start(), in its order (a
                                       // region sharing another's pages: that one's count)
};

bool supported();
// window: the share of the stored pages given back at a time (at least 256 pages); cap: faults after which the gate gives every page
// back and stops counting (an operation reading hundreds of times finishes at RAM speed), as a
// multiple of the stored pages.
void start(const std::vector<Region>& regions, double window, double cap);
Counts stop();  // every page given back, the handler removed
// Whether a started gate holds any page of [p, p + bytes): the gate stands in for a storage past
// the memory, so the call's plan takes it as streamed (core::Plan::of).
bool covers(const void* p, size_t bytes);
// A plan's declared passes (Counts::declared), while a gate runs; nothing otherwise.
void declare(double passes);

}  // namespace pycauset::core::read_gate
