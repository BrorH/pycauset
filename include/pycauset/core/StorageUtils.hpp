#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>

#include "pycauset/core/Types.hpp"

namespace pycauset {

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
