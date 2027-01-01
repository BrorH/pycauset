// Keys: the shared layers' doors, locked at compile time (documentation/dev/design/LAYER_ENFORCEMENT.md §2).
//
// A function only a shared layer may call takes a key. A key is made only by its macro
// (PYCAUSET_RAW), which checks, while compiling, that the file it is written in is one of the
// layer's files or one of the legacy files still waiting to be moved onto the layer. Anywhere
// else the key cannot be made and the call does not compile:
//
//     T* DenseMatrix<T>::data(key::Raw);                 // writable storage: the sink's to hand out
//     uint64_t* w = bits.data(PYCAUSET_RAW);             // compiles in a layer file or a legacy file only
//
// key::Raw guards writable storage pointers (a result's bytes: io::Stored / io::write_rows and the
// families' sinks hand them out). key::Read guards the read pointers (the const data() of the
// storage classes, MemoryMapper::get_data() const): a kernel that reads a storage's bytes itself
// reads past the stored-rows source and the value reader, which own every read (one read path:
// ONE_READ_PATH.md; LAYER_ENFORCEMENT.md §2.2). Its legacy list (LegacyReadGrants.inc) is the
// reader rewrite's work list: a file leaves it when its reads go through the source.
//
// key::Scratch guards the buffer pool's raw blocks (core::pool_acquire, pool_acquire_aligned):
// memory that no plan is charged for. A kernel takes its working memory as core::PoolScratch,
// which charges the call's governing plan and is held against its claims (§2.3); only core, which
// places storage and owns the plan, takes blocks from the pool itself.
//
// key::Element guards the accessors of a single value (get, set, get_element_as_double, ...): a kernel that
// asks for one value a call is slow on every large operand, and nothing showed it. It is the last parameter of the
// accessor, a default argument (PYCAUSET_CALLER_ELEMENT) that takes the caller's file, so a call is written as before and
// does not compile in a file that is not on the list.
//
// key::New guards the making of new storage (the storage classes' constructors of a new matrix or vector,
// PersistentObject::new_storage). It has no list of files: only ObjectFactory makes one, for the storage a plan makes
// (core::Plan::make), so every result and temporary is declared to the plan that places it.
//
// key::NewBytes guards the bytes below it (MemoryMapper's creating constructor): only PersistentObject makes one, so a
// routine cannot make a mapper of its own and build a class over it.
//
// This file, LegacyRawGrants.inc, LegacyReadGrants.inc, LegacyElementGrants.inc, LegacyScratchGrants.inc and cmake/enforcement/ are
// guard files: tools/check_pr_rules.py fails a PR that changes them without the `layer-guards` label,
// which only Bror gives (an entry added to a legacy list also waits for his sign-off: SIGNOFF.md).
// kLegacyRaw only ever shrinks: a file leaves it the day its writes go through the sink
// (tools/check_doors.py fails on a granted file that no longer uses the key, and lists the uses
// of every file: tools/doors.json, which only shrinks). Never add a file to it to make new code
// compile: move the new code onto the layer instead.
#pragma once

#include <cstddef>
#include <source_location>
#include <span>
#include <string_view>

class PersistentObject;

namespace pycauset {
class ObjectFactory;
}

namespace pycauset::key {

// The layer's own files: the storage classes, core (the sink, the source, the mapper) and the
// access planner. A directory entry ends with '/'.
inline constexpr std::string_view kLayerFiles[] = {
    "include/pycauset/core/",
    "src/core/",
    "include/pycauset/matrix/",
    "src/matrix/",
    "include/pycauset/vector/",
    "src/vector/",
    "include/pycauset/math/Access.hpp",
};

// Files that still write a result's storage themselves (the shared-layer audit's W list, and
// the first build with the key). Shrink only.
inline constexpr std::string_view kLegacyRaw[] = {
#include "pycauset/core/LegacyRawGrants.inc"
};

// The read layer's files: the storage layer's, and the value reader (values::Reader), which every
// family reads through (one read path: ONE_READ_PATH.md).
inline constexpr std::string_view kReadFiles[] = {
    "include/pycauset/core/",
    "src/core/",
    "include/pycauset/matrix/",
    "src/matrix/",
    "include/pycauset/vector/",
    "src/vector/",
    "include/pycauset/math/Access.hpp",
    "src/math/Values.hpp",
    "tests/",  // (the engine's C++ tests check stored bytes)
};

// Files that still read a storage's bytes through its own pointer (the read key's legacy list: the
// reader rewrite's work list, ONE_READ_PATH.md). Shrink only.
inline constexpr std::string_view kLegacyRead[] = {
#include "pycauset/core/LegacyReadGrants.inc"
};

// The files that ask a storage for one value at a time by right: the storage classes.
inline constexpr std::string_view kElementFiles[] = {
    "include/pycauset/matrix/",
    "src/matrix/",
    "include/pycauset/vector/",
    "src/vector/",
    "tests/",
};
// The files that still do, each with its reason in tools/doors.json (kind `element`). Shrink only.
inline constexpr std::string_view kLegacyElement[] = {
#include "pycauset/core/LegacyElementGrants.inc"
};

// The files that take raw blocks from the buffer pool (key::Scratch): the memory layer itself.
inline constexpr std::string_view kScratchFiles[] = {
    "include/pycauset/core/",
    "src/core/",
};
// Files still granted key::Scratch outside core. Shrink only. (The empty first entry grants
// nothing: the list is empty, and an array cannot be.)
inline constexpr std::string_view kLegacyScratch[] = {
    "",
#include "pycauset/core/LegacyScratchGrants.inc"
};

namespace detail {
#if !defined(PYCAUSET_SOURCE_DIR) || !defined(PYCAUSET_BINARY_DIR)
#error "PYCAUSET_SOURCE_DIR and PYCAUSET_BINARY_DIR (set by cmake/enforcement/Enforcement.cmake) anchor the key grants"
#endif

consteval char plain(char c) {
    if (c == '\\') return '/';
#ifdef _WIN32  // (a case-insensitive file system: MSVC's /FC writes __FILE__ in lower case)
    if (c >= 'A' && c <= 'Z') return static_cast<char>(c - 'A' + 'a');
#endif
    return c;
}

// A path made absolute and plain, as "/seg/seg/...": '/' separators, "." and ".." folded, a
// drive ("c:") a segment like any other; lower case on Windows.
struct Path {
    char c[1024] = {};
    size_t n = 0;
    consteval void push(char ch) {
        if (n + 1 >= sizeof c) throw "Keys.hpp: a source path longer than 1023 characters";
        c[n++] = ch;
    }
    consteval std::string_view view() const { return std::string_view(c, n); }
};
consteval bool absolute(std::string_view p) {
    return (!p.empty() && (p[0] == '/' || p[0] == '\\')) || (p.size() > 1 && p[1] == ':');
}
// `file` as the compiler was given it (__FILE__), under `base` when it is relative.
consteval Path resolved(std::string_view base, std::string_view file) {
    Path raw;
    if (!absolute(file)) {
        for (char ch : base) raw.push(plain(ch));
        raw.push('/');
    }
    for (char ch : file) raw.push(plain(ch));
    Path out;
    for (size_t i = 0; i < raw.n;) {
        size_t j = i;
        while (j < raw.n && raw.c[j] != '/') ++j;
        const std::string_view seg(raw.c + i, j - i);
        if (seg == "..") {
            while (out.n > 0 && out.c[out.n - 1] != '/') --out.n;
            if (out.n > 0) --out.n;  // (its '/')
        } else if (!seg.empty() && seg != ".") {
            out.push('/');
            for (char ch : seg) out.push(ch);
        }
        i = j + 1;
    }
    return out;
}
// Whether the resolved `file` is the repository's `entry` (a path under `root`; a directory
// entry, ending with '/': a file under it).
consteval bool is_entry(std::string_view root, std::string_view file, std::string_view entry) {
    if (entry.empty()) return false;
    if (file.size() < root.size() + 1 + entry.size()) return false;
    if (file.substr(0, root.size()) != root || file[root.size()] != '/') return false;
    const std::string_view rest = file.substr(root.size() + 1);
    const bool dir = entry.back() == '/';
    if (!dir && rest.size() != entry.size()) return false;
    for (size_t i = 0; i < entry.size(); ++i)
        if (rest[i] != plain(entry[i])) return false;
    return true;
}
// A key's grants: the layer's files and its legacy list.
struct Grants {
    std::span<const std::string_view> layer, legacy;
};
inline constexpr Grants kRawGrants{kLayerFiles, kLegacyRaw};
inline constexpr Grants kReadGrants{kReadFiles, kLegacyRead};
inline constexpr Grants kScratchGrants{kScratchFiles, kLegacyScratch};
inline constexpr Grants kElementGrants{kElementFiles, kLegacyElement};
consteval bool listed(std::string_view root, std::string_view file, Grants g) {
    for (std::string_view e : g.layer)
        if (is_entry(root, file, e)) return true;
    for (std::string_view e : g.legacy)
        if (is_entry(root, file, e)) return true;
    return false;
}
// Whether `file` (__FILE__ of a build of the repository at `root` in the directory `build`) is
// granted the key. The compiler is given a file's path in one of three forms, by the generator,
// the compiler cache and the packager's flags: absolute (Makefiles; MSVC's /FC); relative to the
// build directory, where the compiler runs (Ninja with the build inside the tree; ccache's
// base_dir); relative to the root (a prefix map that writes the root as "."). A path that is
// none of these is not granted: the build then fails loudly, in the layer's own files first.
consteval bool granted_in(std::string_view root, std::string_view build, std::string_view file, Grants g = kRawGrants) {
    const Path r = resolved("", root);
    if (listed(r.view(), resolved(build, file).view(), g)) return true;
    return !absolute(file) && listed(r.view(), resolved(root, file).view(), g);
}
consteval bool granted(std::string_view file, Grants g = kRawGrants) {
    return granted_in(PYCAUSET_SOURCE_DIR, PYCAUSET_BINARY_DIR, file, g);
}
}  // namespace detail

class Raw {
public:
    // The key of the file this is written in (PYCAUSET_RAW): does not compile outside the granted
    // files. `where` is the compiler's own record of the call, never an argument: a key cannot be
    // made for another file's name.
    static consteval Raw here(std::source_location where = std::source_location::current()) {
        if (!detail::granted(where.file_name()))
            throw "this file may not touch a result's storage itself: write through io::Stored / io::write_rows "
                  "(LAYER_ENFORCEMENT.md), or the family's sink";
        return Raw();
    }

private:
    constexpr Raw() = default;
};

class Read {
public:
    // The key of the file this is written in (PYCAUSET_READ): does not compile outside the layer's
    // files and the read key's legacy list.
    static consteval Read here(std::source_location where = std::source_location::current()) {
        if (!detail::granted(where.file_name(), detail::kReadGrants))
            throw "this file may not read a storage's bytes itself: read through the value reader (values::Reader) "
                  "or the stored-rows source (io::StoredRows; ONE_READ_PATH.md, LAYER_ENFORCEMENT.md §2.2)";
        return Read();
    }

private:
    constexpr Read() = default;
};

class Element {
public:
    // The key of the file an accessor is called in: the accessor's default argument is the location
    // of the call (PYCAUSET_CALLER_ELEMENT), converted here while compiling. Empty: nothing is passed.
    consteval Element(std::source_location where) {
        if (!detail::granted(where.file_name(), detail::kElementGrants))
            throw "this file may not read or write a storage one value at a time: read rows through the value "
                  "reader (values::Reader), write them through io::write_rows (LAYER_ENFORCEMENT.md)";
    }
};

class Scratch {
public:
    // The key of the file this is written in (PYCAUSET_SCRATCH): does not compile outside core.
    static consteval Scratch here(std::source_location where = std::source_location::current()) {
        if (!detail::granted(where.file_name(), detail::kScratchGrants))
            throw "this file may not take memory from the buffer pool itself: take a kernel's working memory as "
                  "core::PoolScratch<T>(n), charged to the call's plan (LAYER_ENFORCEMENT.md §2.3)";
        return Scratch();
    }

private:
    constexpr Scratch() = default;
};

class New {
    friend class pycauset::ObjectFactory;
    constexpr explicit New() = default;
};

class NewBytes {
    friend class ::PersistentObject;
    constexpr explicit NewBytes() = default;
};

}  // namespace pycauset::key

// The key to a storage's writable bytes, checked against the file it is written in.
#define PYCAUSET_RAW ::pycauset::key::Raw::here()
// The key to a storage's bytes for reading.
#define PYCAUSET_READ ::pycauset::key::Read::here()
// The default argument of a single-value accessor: the place that calls it.
#define PYCAUSET_CALLER_ELEMENT ::std::source_location::current()
// The key to the buffer pool's raw blocks (memory no plan is charged for).
#define PYCAUSET_SCRATCH ::pycauset::key::Scratch::here()
