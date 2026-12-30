#pragma once
// The memory budget: the one figure every placement question and kernel asks
// (documentation/dev/design/MEMORY_PLAN.md §3.1).
//
// One account (MemoryBudget.cpp): every figure below is arithmetic on one reading of the OS's
// memory (the governor's, the only place it comes in) and the engine's own ledger: the claims of
// running calls (counted until the pool lends their memory, then in the process's memory), the
// holds and set_memory_limit. Room is conserved by construction: holding
// B bytes lowers every figure by B once, and what is given back comes back
// (tests/engine/test_room_conservation.py, on the Linux and Windows runners).
//
// room() is the memory PyCauset may still take: the free figure less the reserve and what is
// still owed to the engine (claims not drawn, the dirty budget, held pages not yet in memory),
// within the cap less what the process holds. Code outside core/ never reads the governor's figures itself (tools/check_memory.py): it
// asks whether something fits, or claims what it will allocate for the length of the call.
// Values never depend on the budget; only routes and places do.

#include "pycauset/core/Doors.hpp"
#include <cstdint>
#include <string>

namespace pycauset::core::budget {

// The memory PyCauset may still take, in bytes (0 when there is none, or no figure from the OS).
PYCAUSET_DOOR(budget) uint64_t room();
// Whether the OS gives a figure at all (a platform without one: no check refuses on it).
PYCAUSET_DOOR(budget) bool known();
// Bytes claimed by running calls and held by the engine's standing mechanisms (the ledger;
// diagnostics and the governor's placement).
PYCAUSET_DOOR(budget) uint64_t claimed();
// Of it, the claims of running calls alone (no standing holds): the memory account's check
// compares the process's private memory with these (MemoryPlan.hpp, Plan::last_account).
PYCAUSET_DOOR(budget) uint64_t claims();

// Memory the engine holds across calls (MEMORY_PLAN.md §3.7), counted with the claims while it is
// held: the write-behind's dirty-data budget (unwritten pages of PyCauset's files) and the
// resident parts of its mappings (Windows), and the pages of freed temporaries still being
// closed (MemoryMapper's Closer: in memory until their mapping goes). Each holder sets its own
// current figure.
enum class Held { dirty, resident, closing };
void hold(Held kind, uint64_t bytes);
uint64_t held(Held kind);
// The memory PyCauset holds only by choice, given back before a refusal: the temporaries still
// being closed waited for (Held::closing), the write-behind's resident parts released
// (Held::resident, Windows: write_behind_release_resident), the pool's freed blocks returned to
// the system (BufferPool.hpp). True when there was any. A plan or a claim that would refuse asks it once
// and reads the room again: a call straight after `del` of a large result, or after the pool
// kept a freed one, was refused ("about 0 MB are free") with the room back 30-500 ms later.
// PyCauset's own mapped file pages are a second, later step (GiveBack::files): every write-behind
// view written and released, clean ones out of the page cache (catalog 723). Only when the first
// did not make the room: a call's own operands are often among them, read again once dropped
// (sum(A + B.T, axis=0) in a 1.5 GB cgroup, 0.3 s to 2.1 s with both at once).
// Defined beside the Closer (MemoryMapper.cpp).
// The file pages only while no call is running (no governing plan, no claim): a running call's
// operands are among them, and paged out under it every slab came back from the disk (review
// part 16: B.T.astype(int8) of an 804 MB file in 512 MB, 2.1x reads to 35.6x). So the outermost
// plan about to refuse, or an export, asks it; a claim inside a call never does.
enum class GiveBack { held, files };
PYCAUSET_DOOR(budget) bool give_back(GiveBack what = GiveBack::held);
// room() as it would be after give_back(GiveBack::held): what a plan decides by, so that memory
// held by choice (the write-behind's resident parts of a just-loaded file, which are owed while
// their pages are not in memory yet) does not take the room from the call (an inverse of a loaded
// 23 GB file on a 32 GB machine was planned in 5.3 GB of 21.3: the load's view had been given a
// 16 GB resident part). The plan gives it back when its pick needs more than room().
PYCAUSET_DOOR(budget) uint64_t room_giving_back_held();
// A call is running: a governing plan lives (MemoryPlan.cpp counts them) or a claim is held.
PYCAUSET_DOOR(budget) void plan_governs(int delta);
PYCAUSET_DOOR(budget) bool calls_running();
// The room the held memory may use: room() with the held memory given back (what the write-behind
// sizes its budget and the resident parts from, and the figure its passes are measured against).
PYCAUSET_DOOR(budget) uint64_t room_for_held();
// The memory a mapped file's pages may still fill: the available figure less the reserve, within
// the cap. The claims are not taken off: what they allocated is already out of the available
// figure, and counted again a product's own claim made the write-behind release the pages it
// was writing (521). The write-behind's passes run while the files to come pass it.
PYCAUSET_DOOR(budget) uint64_t room_for_files();

// Whether `bytes` more fit: in the room, or (Margin::half) in the free memory less half the
// reserve (at most half the default reserve), for an allocation that is not PyCauset's own (an export into NumPy): it may use
// PyCauset's share of the reserve, never the machine's (an export that took the free memory to
// 0 froze the machine as any other allocation).
enum class Margin { reserve, half };
PYCAUSET_DOOR(budget) bool fits(uint64_t bytes, Margin margin = Margin::reserve);

// The one refusal of a fit (MemoryError in Python; every "does not fit" is this text): `what`
// needs about `need` bytes of RAM, more than its room (room(), or with Margin::half an export's;
// `extra`: a caller's claim a nested plan may draw from). The text names what bounded the room,
// the machine's free memory less the reserve or set_memory_limit less what PyCauset holds, with
// both figures, says nothing was allocated, and ends with `hint` (what to do instead).
PYCAUSET_DOOR(budget) [[noreturn]] void refuse(const std::string& what, uint64_t need, const char* why = "", const char* hint = "",
                         Margin margin = Margin::reserve, uint64_t extra = 0);
// Bytes as a person reads them in a message ("3.2 GB", "512 MB").
PYCAUSET_DOOR(budget) std::string human(double bytes);

// Below this an allocation always fits: in RAM whatever the room (place_in_ram), a working
// memory a plan or a claim never refuses, an export the guard never refuses (fits with
// Margin::half). fits(Margin::reserve) has no floor: the copy-on-write check of a loaded file's
// writes adds up many small ones. With a limit below what the process holds (or the free memory
// below the reserve) the room is 0, and without the floor `repr` of a 3 x 3 matrix and `solve`
// of a 16 x 16 one were refused ("needs about 0 MB").
inline constexpr uint64_t kSmallBytes = uint64_t{1} << 20;

// What the machine (or the container's cgroup) can still give, less the reserve: room() without
// set_memory_limit and without the claims. Memory held only to be reused (the buffer pool's
// floor, BufferPool.cpp) is kept out of this, never out of a cap the user chose: in a 500 MB
// cgroup the pool kept 129-171 MB of freed blocks and the next product was killed by the kernel.
PYCAUSET_DOOR(budget) uint64_t machine_room();

// A cap on the memory PyCauset may hold, for sharing a machine (pc.set_memory_limit; 0: none).
// With a cap, room() is also at most the cap less PyCauset's own private memory (the governor's
// process_private: Linux resident less shared, Windows private commit), less the claims.
void set_limit(uint64_t bytes);
uint64_t limit();

// The calling thread's placement request (storage="disk", max_in_ram_bytes): a new storage of
// more than `ram_up_to` bytes goes to a file (0: every one); -1, the default: no request, the
// budget decides alone; kInRam: every one in RAM whatever the room (a test's operand in memory
// while other processes take the machine's: placement by the room is a heuristic). Returns the
// previous request, to restore. An operation's worker thread takes on its caller's (LongRun's
// run_step_watched).
inline constexpr int64_t kInRam = -2;
int64_t set_thread_request(int64_t ram_up_to);
PYCAUSET_DOOR(budget) int64_t thread_request();

// Where a new storage of `bytes` goes: true for RAM. The thread's request first; then RAM for
// storage the call's plan has claimed (`claimed`: MemoryPlan.hpp); below 1 MiB RAM
// whatever the room (as a file it frees next to nothing and costs a file's creation and
// removal); otherwise the room, and the pressure: while rising, twice the reserve kept free
// above it; while high, only up to 64 MB (a file's pages are the OS's to reclaim, private
// memory is not).
PYCAUSET_DOOR(budget) bool place_in_ram(uint64_t bytes, bool claimed = false);

// Of a mapped file range of `bytes` at `p` that a routine reads front to back, pass after pass,
// the bytes from its start that can stay in memory between passes (all of them, `bytes`, when
// the range fits whole), with `in_flight` more of it in memory while a pass runs when it is kept
// in part (the panel computed on and the next one asked for): the room plus
// what of the range is in memory now (the room counts it as used) and the write-behind's resident
// part of it (held for it in the ledger, so not a claim against it), at most the machine's or
// cgroup's total less PyCauset's private memory, its other mapped files' pages and the claims.
// Pages past it are let go first after their use (io::StoredRows), so a pass reads only
// the range less what stays, where the LRU would evict every page before its next use (528: a
// 1.02 GB file in 1 GiB read 130 GB in 155 passes). A claim made for the range's own pages (a
// plan's RAM route whose working memory is the operand's file: Claim's `pages`) is left out of
// the claims, as the write-behind's resident part is (counted against it, a 128 MB file in a
// 346 MB container was let go at every pass: 117 ms against 19). An estimate: it moves reads,
// never values.
PYCAUSET_DOOR(budget) uint64_t keep_resident(const void* p, uint64_t bytes, uint64_t in_flight);

// Working memory for the length of a call. Granted: `want` when it fits the room, else what fits
// (halved while the pressure is rising, `min` only while it is high), never below `min`; below
// `min` the claim throws pycauset::storage_error naming `what` before anything is allocated.
// `pages`, when given, is the mapped range whose pages the claim is for (keep_resident).
// Min::overdraft: `min` is granted past the room, never refused (Plan::step's floor: the memory
// below which a step reads its operand several times over; counted in claimed() like any claim).
struct Pages {
    const void* p = nullptr;
    uint64_t bytes = 0;
};
// The memory a step may take by giving back PyCauset's file pages in memory: the larger of
// room_for_files() and those pages (the process's mapped file pages; on Windows the working set's
// shared part). Past the memory they are all the cache there is: 3.4 GB of an operand's pages,
// read by the call before, beside 8 MB available (Plan::step's floor, catalog 487; neither the
// range the step reads, cold, nor the pages the call itself brought in count them). Never past
// what set_memory_limit leaves: the limit caps what PyCauset holds, and the clean pages given back
// were not held (a tall A.T.copy()'s floor of 400 MB under a 300 MB limit: catalog 712).
PYCAUSET_DOOR(budget) uint64_t room_giving_back_files();
enum class Min { refused, overdraft };
class Claim {
public:
    Claim(uint64_t min, uint64_t want, const char* what, Pages pages = {}, Min floor = Min::refused);
    ~Claim();
    Claim(const Claim&) = delete;
    Claim& operator=(const Claim&) = delete;
    uint64_t bytes() const { return bytes_; }
    uint64_t min() const { return min_; }
    Pages pages() const { return pages_; }

private:
    uint64_t bytes_;
    Pages pages_;
    uint64_t min_;
};

}  // namespace pycauset::core::budget
