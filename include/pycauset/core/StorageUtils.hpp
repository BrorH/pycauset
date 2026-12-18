#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>

#include "pycauset/core/Types.hpp"

namespace pycauset {

// --- Storage Configuration ---

// Global configuration for memory threshold
void set_memory_threshold(uint64_t bytes);
uint64_t get_memory_threshold();

// A threshold for objects created on the calling thread only (-1: none, the global one
// applies). Per-call placement (`storage="disk"`, `max_in_ram_bytes`) sets this one, so
// other threads' objects keep the global threshold meanwhile.
// Returns the previous override, to restore.
int64_t set_thread_memory_threshold(int64_t bytes);
// This thread's override (-1: none), for an operation's worker thread to take on.
int64_t thread_memory_threshold();
// The threshold that places an object created on this thread.
uint64_t placement_threshold();

// Paths cross the engine as UTF-8 std::string (pybind11's str, the mapper's file names). A
// narrow string given to std::filesystem::path is read in the ANSI code page under MSVC, so a
// non-ASCII directory (C:\\Users\\Bjørn) became another one: these two convert both ways.
inline std::filesystem::path path_from_utf8(const std::string& s) {
    return std::filesystem::path(std::u8string(s.begin(), s.end()));
}
inline std::string utf8_of(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

std::filesystem::path get_storage_root();
void set_storage_root(const std::filesystem::path& root);
std::string make_unique_storage_file(const std::string& prefix);

}
