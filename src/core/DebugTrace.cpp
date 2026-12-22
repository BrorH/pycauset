#include "pycauset/core/DebugTrace.hpp"

#include <atomic>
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
// The state this thread writes: its own, or (a blocking step's thread, core::run_step_watched)
// the calling thread's, which waits meanwhile, so the caller reads its operation's traces.
thread_local State* t_state = &t_own;
std::atomic<EventSink> g_sink{nullptr};
thread_local std::string t_last_event;  // the last kernel event of this thread (repeats are not sent)
}  // namespace

void set_event_sink(EventSink sink) { g_sink.store(sink); }
bool events_on() { return g_sink.load(std::memory_order_relaxed) != nullptr; }
void event(const char* kind, const std::string& text) {
    if (const EventSink sink = g_sink.load()) sink(kind, text.c_str());
}

void* current_state() { return t_state; }
void use_state(void* state) { t_state = state ? static_cast<State*>(state) : &t_own; }

void set_last(const char* value) {
    State& s = *t_state;
    s.last = value ? value : "";
    if (!s.marks.empty()) s.log.push_back(s.last);
    if (events_on() && s.last != t_last_event) {
        t_last_event = s.last;
        event("kernel", s.last);
    }
}

void log_only(const char* value) {
    State& s = *t_state;
    if (!s.marks.empty()) s.log.push_back(value ? value : "");
}

bool logging() { return !t_state->marks.empty(); }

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
