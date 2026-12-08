#include "pycauset/core/DebugTrace.hpp"

#include <vector>

namespace pycauset::debug_trace {

namespace {
struct State {
    std::string last, last_io;
    std::vector<std::string> log;
    // Logs nest (the atlas logs around an operation that writes its own IO trace): each
    // start_log() marks where its entries begin; stop_log() returns them and leaves the outer
    // log's entries in place.
    std::vector<size_t> marks;
};
thread_local State t_own;
// The state this thread writes: its own, or (an operation's worker thread, core::run_watched)
// the calling thread's, which waits meanwhile, so the caller reads its operation's traces.
thread_local State* t_state = &t_own;
}  // namespace

void* current_state() { return t_state; }
void use_state(void* state) { t_state = state ? static_cast<State*>(state) : &t_own; }

void set_last(const char* value) {
    State& s = *t_state;
    s.last = value ? value : "";
    if (!s.marks.empty()) s.log.push_back(s.last);
}

void log_only(const char* value) {
    State& s = *t_state;
    if (!s.marks.empty()) s.log.push_back(value ? value : "");
}

void start_log() {
    State& s = *t_state;
    s.marks.push_back(s.log.size());
}

std::vector<std::string> stop_log() {
    State& s = *t_state;
    if (s.marks.empty()) return {};
    const size_t mark = s.marks.back();
    s.marks.pop_back();
    std::vector<std::string> out(s.log.begin() + static_cast<std::ptrdiff_t>(mark), s.log.end());
    if (s.marks.empty()) s.log.clear();
    return out;
}

void clear() { t_state->last.clear(); }
std::string get_last() { return t_state->last; }
void set_last_io(const char* value) { t_state->last_io = value ? value : ""; }
void clear_io() { t_state->last_io.clear(); }
std::string get_last_io() { return t_state->last_io; }

} // namespace pycauset::debug_trace

#include "pycauset/core/AccessCounter.hpp"

namespace pycauset::access_counter {

std::atomic<bool> g_enabled{false};
std::atomic<uint64_t> g_count{0};

} // namespace pycauset::access_counter
