#pragma once

#include <string>
#include <vector>

namespace pycauset::debug_trace {

// Test-only hook used to verify kernel dispatch paths.
// Stored as a thread_local string so concurrent operations don't clobber each other.
void set_last(const char* value);
void clear();
std::string get_last();

// Record every set_last() on this thread between start_log() and stop_log() (operation atlas:
// one operation can run several kernels, e.g. a write-out then BLAS).
void start_log();
// An entry of the kernel log only (between start_log and stop_log), leaving get_last() as it was:
// facts about a call that are not its kernel (the I/O route of an operand, core/RangeReader.hpp).
void log_only(const char* value);
// Whether this thread is logging (a log_only entry that takes work to build is built only then).
bool logging();
std::vector<std::string> stop_log();

// This thread's trace state, and writing another thread's for a while (an operation's worker
// thread writes its caller's, core::run_step_watched; nullptr: its own again).
void* current_state();
void use_state(void* state);

// Debug-mode events (`pycauset.debug_mode`): what the engine decides while it works, one line
// each, sent to a sink (the bindings write it to stderr; none: off, the default, and an event
// costs one atomic load). Kinds: "kernel" (each set_last() that differs from this thread's
// previous one: the routine a call chose, e.g. cpu.solve.lu_trsm) and "storage" (an object
// placed in a file instead of RAM, and why).
using EventSink = void (*)(const char* kind, const char* text);
void set_event_sink(EventSink sink);
bool events_on();
void event(const char* kind, const std::string& text);

// Separate IO accelerator trace channel so IO hints don't clobber kernel traces.
void set_last_io(const char* value);
void clear_io();
std::string get_last_io();

} // namespace pycauset::debug_trace
