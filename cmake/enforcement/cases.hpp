// The paired cases' statement (LAYER_ENFORCEMENT.md §6), written once so the granted and the
// ungranted file of a pair compile the same tokens: only the path of the file differs. Compiled
// with cmake/enforcement/root as the repository root, so it uses the keys alone (the engine's
// own headers hold their keys under the real root).
#pragma once
#include "pycauset/core/Keys.hpp"

struct Locked {
    double value = 0.0;
    double* data(pycauset::key::Raw) { return &value; }
    const double* data(pycauset::key::Read) const { return &value; }
};

// Takes the key to a storage and writes through it.
#define PYCAUSET_PLANTED_RAW_WRITE \
    void planted(Locked& m) { m.data(PYCAUSET_RAW)[0] = 1.0; }

// Takes the read key to a storage and reads through it.
#define PYCAUSET_PLANTED_READ \
    double planted_read(const Locked& m) { return m.data(PYCAUSET_READ)[0]; }
// A door that takes the scratch key (the buffer pool's raw blocks: core::pool_acquire).
struct LockedPool {
    static void* take(pycauset::key::Scratch) { return nullptr; }
};
// Takes the scratch key and a raw block with it.
#define PYCAUSET_PLANTED_POOL_TAKE \
    void* planted_take() { return LockedPool::take(PYCAUSET_SCRATCH); }
// A door that takes the element key as the accessors do: its default argument, the place of the call.
struct LockedElement {
    double get(pycauset::key::Element = PYCAUSET_CALLER_ELEMENT) const { return 0.0; }
};
// Reads one value.
#define PYCAUSET_PLANTED_ELEMENT_GET \
    double planted_get(const LockedElement& m) { return m.get(); }
