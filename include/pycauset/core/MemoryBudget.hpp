#pragma once
// The memory budget: the one figure every placement question and kernel asks
// (documentation/dev/design/MEMORY_PLAN.md §3.1).
//
// room() is the memory PyCauset may still take: the governor's available figure (the OS's, a
// cgroup's room if tighter; PyCauset's own mapped files counted once) less the reserve, less the
// working memory that running calls have claimed. Code outside core/ never reads the governor's
// figures itself (tools/check_memory.py): it asks whether something fits, or claims what it will
// allocate for the length of the call.
//
// A claim counts in full while it lives, also once its memory is allocated (and so already gone
// from the OS's figure): that errs on the safe side, by at most the claims of running calls.
// Values never depend on the budget; only routes and places do.

#include <cstdint>

namespace pycauset::core::budget {

// The memory PyCauset may still take, in bytes (0 when there is none, or no figure from the OS).
uint64_t room();
// Whether the OS gives a figure at all (a platform without one: no check refuses on it).
bool known();
// Bytes claimed by running calls (the ledger; diagnostics and the governor's placement).
uint64_t claimed();

// Whether `bytes` more fit: in the room, or (Margin::none) in the free memory without the
// reserve, for an allocation that is not PyCauset's own (an export into NumPy).
enum class Margin { reserve, none };
bool fits(uint64_t bytes, Margin margin = Margin::reserve);

// A cap on the memory PyCauset may hold, for sharing a machine (pc.set_memory_limit; 0: none).
// With a cap, room() is also at most the cap less PyCauset's own private memory (the governor's
// process_private: Linux resident less shared, Windows private commit), less the claims.
void set_limit(uint64_t bytes);
uint64_t limit();

// The calling thread's placement request (storage="disk", max_in_ram_bytes): a new storage of
// more than `ram_up_to` bytes goes to a file (0: every one); -1, the default: no request, the
// budget decides alone. Returns the previous request, to restore. An operation's worker thread
// takes on its caller's (LongRun's run_step_watched).
int64_t set_thread_request(int64_t ram_up_to);
int64_t thread_request();

// Where a new storage of `bytes` goes: true for RAM. The thread's request first; then RAM for
// storage the call's plan has claimed (`claimed`: MemoryPlan.hpp); below 1 MiB RAM
// whatever the room (as a file it frees next to nothing and costs a file's creation and
// removal); otherwise the room, and the pressure: while rising, twice the reserve kept free
// above it; while high, only up to 64 MB (a file's pages are the OS's to reclaim, private
// memory is not).
bool place_in_ram(uint64_t bytes, bool claimed = false);

// Storage built only to make the passes that follow faster (bits built from points, from a
// closure's pairs) takes at most this: half the room, the rest left to the work itself.
uint64_t derived_share();

// Working memory for the length of a call. Granted: `want` when it fits the room, else what fits
// (halved while the pressure is rising, `min` only while it is high), never below `min`; below
// `min` the claim throws pycauset::storage_error naming `what` before anything is allocated.
class Claim {
public:
    Claim(uint64_t min, uint64_t want, const char* what);
    ~Claim();
    Claim(const Claim&) = delete;
    Claim& operator=(const Claim&) = delete;
    uint64_t bytes() const { return bytes_; }

private:
    uint64_t bytes_;
};

}  // namespace pycauset::core::budget
