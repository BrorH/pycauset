#pragma once
// The I/O ledger (documentation/dev/design/ONE_PASS.md, D5): what a call actually read and wrote,
// per storage, so that it can be compared with what the call declared.
//
// Four counts per storage (keyed by its data's first byte, MemoryMapper::get_data()):
//   read     bytes read from its file by an explicit read (the stored-rows source's pread /
//            ReadFile, the sink's read-back), as issued: sector rounding and cancelled prefetches
//            included (they were read from the device);
//   put      bytes handed to the shared writer for it (RangeWriter::put: either route);
//   written  bytes the sink wrote to its file with an explicit write (pwrite / WriteFile);
//   created  its size, when a new file was made for it (MemoryMapper: create_new).
// Reads through a mapping are page faults and are not counted here: the read gate counts them
// (core/ReadGate.hpp, which can gate a file's mapping too), and a call whose plan takes an operand
// as streamed reads it explicitly. A result storage created with nothing put for it was written
// through raw pointers, past the shared writer (the audit's W-list).
//
// Off by default: one relaxed load per explicit read or put. On while a window is open (start /
// stop: tests, tests/engine/io_ledger.py) or for the whole process under PYCAUSET_IO_CHECK=1, when
// every governing plan that declared its operands (Cost::operands) is checked at its end: an
// operand read past (passes + 1) times its bytes is a breach, recorded (take_breaches: the test
// suites fail on one) and written to the kernel log. Never a value or a route change.

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace pycauset::core::io_ledger {

enum class Kind : uint8_t { read, put, written, created };

extern std::atomic<bool> g_on;
void add(Kind k, const void* storage, uint64_t bytes);  // (IoLedger.cpp)

inline void read(const void* storage, uint64_t bytes) {
    if (g_on.load(std::memory_order_relaxed)) add(Kind::read, storage, bytes);
}
inline void put(const void* storage, uint64_t bytes) {
    if (g_on.load(std::memory_order_relaxed)) add(Kind::put, storage, bytes);
}
inline void written(const void* storage, uint64_t bytes) {
    if (g_on.load(std::memory_order_relaxed)) add(Kind::written, storage, bytes);
}
inline void created(const void* storage, uint64_t bytes) {
    if (g_on.load(std::memory_order_relaxed)) add(Kind::created, storage, bytes);
}

// A storage's bytes, as its read route or its creation gave them (the call boundary's check
// divides its reads by them). Recorded while the ledger is on.
void sized(const void* storage, uint64_t bytes);

struct Entry {
    const void* storage = nullptr;
    uint64_t read = 0, put = 0, written = 0, created = 0;
    uint64_t size = 0;  // its bytes (sized, created), 0 when never given
};

// A window: the counts from start() to stop(), per storage touched. Windows may nest and may be
// open on several threads at once (at most 8): each has its own slot, so stop(slot) closes that
// one wherever it is. start returns -1 when every slot is taken (that window counts nothing).
// stop(kNewest) closes the newest open window.
constexpr int kNewest = -2;
int start();
std::vector<Entry> stop(int slot);

// The counts so far of one storage (a plan's baseline).
Entry totals(const void* storage);

// The operation names entered (core::OperationName, outermost) while the ledger is on, since the
// last take: which public operations a measured run exercised (the coverage test).
void seen(const char* operation);
std::vector<std::string> take_seen();

// The call boundary (core::OperationName, outermost: every public function, method and operator).
// Under the check every call is a window, and when it ends each storage it touched is held to
// the strict default unless a plan of the call declared more for it (declare):
//   read     at most (passes + SLACK) x its bytes, passes 1 when nothing declared it;
//   put      at most (1 + SLACK) x the size of a file the call made;
//   a file of 1 MiB or more the call made with nothing put for it: written past the shared writer.
// A breach is recorded (take_breaches; the test suites fail on one) and logged; nothing else
// changes. Reads through a mapping are page faults and are invisible here: the stored-rows source
// is the one read path (documentation/dev/design/ONE_READ_PATH.md), and the atlas's I/O column
// counts the faults of any read that still bypasses it.
void call_begin(const char* operation) noexcept;
void call_end() noexcept;
// A plan of the running call declares that it reads `storage` `passes` times (Plan's Cost::operands).
// plan_begin: an outermost plan starts (not a nested one); the passes of the call's outermost plans
// add up, a nested plan's are within its outer plan's.
void plan_begin() noexcept;
void declare(const void* storage, double passes);

// PYCAUSET_IO_CHECK=1 (read once): the ledger is on for the process and plans are checked.
bool checking();
void set_checking(bool on);  // (tests: the same switch at run time)
void breach(const std::string& what);
std::vector<std::string> take_breaches();

}  // namespace pycauset::core::io_ledger
