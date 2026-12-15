// How long the worker threads of every OpenBLAS in the process spin after a call (documentation/dev/R2.md
// 1e: import order must not matter).
//
// After each threaded call an OpenBLAS worker busy-waits for its next job for `thread_timeout`
// cycles (2^28, ~0.1 s, by default) before it sleeps. A library reads OPENBLAS_THREAD_TIMEOUT
// once, when it loads; `import pycauset` sets it to 18 (2^18 cycles, ~0.1 ms) before the engine
// loads, so a library loaded later (ours, NumPy's when pycauset is imported first) spins briefly.
// NumPy imported first had read no value: its workers spun ~0.1 s after every NumPy call, and the
// PyCauset call next to them ran on the cores they held (on 4 cores: matmul 1.6x, det 1.9x, a
// bit-packed product 1.7x, an element-wise add 4x slower; up to 50x elsewhere).
//
// So when the engine loads, every OpenBLAS already loaded gets the timeout the variable names,
// as if it had loaded after it: the static `thread_timeout` of its thread server
// (driver/others/blas_server.c), found in the library's ELF symbol table (scipy-openblas wheels,
// NumPy's and ours, keep it), is set. A library is recognised by OpenBLAS's exported
// `openblas_get_config` (any of its four names), not by a file name. OpenBLAS's public API has
// no setter: the threads callback (openblas_set_threads_callback_function) was tried and
// dropped, since LU (?getrf) bypasses it and keeps spinning NumPy's own workers.
// Linux only: the Windows server waits on events (no spin); macOS is not done (NumPy uses
// Accelerate on arm64). A library whose symbol is missing keeps its value, and
// `_blas_info()["spin"]` shows it.
#include "pycauset/compute/cpu/Blas.hpp"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <unistd.h>
#endif

namespace pycauset {
namespace {

std::mutex g_spin_mutex;
std::vector<std::pair<std::string, unsigned>>& seen_libraries() {
    static auto* libs = new std::vector<std::pair<std::string, unsigned>>();
    return *libs;
}

#if defined(__linux__)
struct Library {
    std::string path;
    ElfW(Addr) base;
};

int collect(dl_phdr_info* info, size_t, void* out) {
    if (info->dlpi_name != nullptr && info->dlpi_name[0] != '\0')
        static_cast<std::vector<Library>*>(out)->push_back({info->dlpi_name, info->dlpi_addr});
    return 0;
}

bool is_openblas(const std::string& path) {
    // Already loaded: RTLD_NOLOAD takes a reference only, given back below.
    void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
    if (handle == nullptr) return false;
    bool found = false;
    for (const char* name : {"openblas_get_config", "openblas_get_config64_", "scipy_openblas_get_config",
                             "scipy_openblas_get_config64_"}) {
        // The library's own definition, not one of its dependencies'.
        Dl_info info{};
        void* f = dlsym(handle, name);
        found = found || (f != nullptr && dladdr(f, &info) != 0 && info.dli_fname != nullptr && path == info.dli_fname);
    }
    dlclose(handle);
    return found;
}

bool read_at(int fd, void* out, size_t bytes, off_t at) {
    return pread(fd, out, bytes, at) == static_cast<ssize_t>(bytes);
}

// The offset of the data object `name` (4 bytes) in the ELF file at `path`, or 0.
ElfW(Addr) find_object(const std::string& path, const char* name) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    ElfW(Addr) found = 0;
    ElfW(Ehdr) eh{};
    if (read_at(fd, &eh, sizeof eh, 0) && std::equal(eh.e_ident, eh.e_ident + SELFMAG, ELFMAG) &&
        eh.e_shentsize == sizeof(ElfW(Shdr))) {
        std::vector<ElfW(Shdr)> sections(eh.e_shnum);
        if (read_at(fd, sections.data(), sections.size() * sizeof(ElfW(Shdr)), static_cast<off_t>(eh.e_shoff))) {
            for (const ElfW(Shdr)& s : sections) {
                if (s.sh_type != SHT_SYMTAB || s.sh_link >= sections.size() || s.sh_entsize != sizeof(ElfW(Sym))) continue;
                const ElfW(Shdr)& str = sections[s.sh_link];
                std::vector<char> names(str.sh_size + 1, '\0');
                std::vector<ElfW(Sym)> syms(s.sh_size / sizeof(ElfW(Sym)));
                if (!read_at(fd, names.data(), str.sh_size, static_cast<off_t>(str.sh_offset)) ||
                    !read_at(fd, syms.data(), syms.size() * sizeof(ElfW(Sym)), static_cast<off_t>(s.sh_offset)))
                    break;
                for (const ElfW(Sym)& sym : syms)
                    if (ELF64_ST_TYPE(sym.st_info) == STT_OBJECT && sym.st_size == 4 && sym.st_shndx != SHN_UNDEF &&
                        sym.st_name < str.sh_size && std::string(&names[sym.st_name]) == name)
                        found = sym.st_value;
            }
        }
    }
    close(fd);
    return found;
}
#endif

}  // namespace

void limit_blas_spin() {
    std::lock_guard<std::mutex> lock(g_spin_mutex);
    seen_libraries().clear();
#if defined(__linux__)
    // OpenBLAS's reading of the variable (openblas_thread_timeout): ignored unless positive,
    // clamped to [4, 30].
    const char* env = std::getenv("OPENBLAS_THREAD_TIMEOUT");
    const int t = env != nullptr ? std::atoi(env) : 0;
    const unsigned want = t > 0 ? 1u << (t < 4 ? 4 : t > 30 ? 30 : t) : 0u;
    std::vector<Library> libs;
    dl_iterate_phdr(collect, &libs);
    for (const Library& lib : libs) {
        if (!is_openblas(lib.path)) continue;
        const ElfW(Addr) offset = find_object(lib.path, "thread_timeout");
        unsigned now = 0;
        if (offset != 0) {
            auto* timeout = reinterpret_cast<unsigned*>(lib.base + offset);
            now = __atomic_load_n(timeout, __ATOMIC_RELAXED);
            // Only a value OpenBLAS could hold (2^4 .. 2^30): anything else is not that variable.
            const bool plausible = now >= (1u << 4) && now <= (1u << 30) && (now & (now - 1)) == 0;
            if (!plausible) {
                now = 0;
            } else if (want != 0) {
                // The workers read it in their spin loop: they spin `want` from their next call.
                __atomic_store_n(timeout, want, __ATOMIC_RELAXED);
                now = want;
            }
        }
        seen_libraries().emplace_back(lib.path, now);
    }
#endif
}

std::vector<std::pair<std::string, unsigned>> blas_spin() {
    std::lock_guard<std::mutex> lock(g_spin_mutex);
    return seen_libraries();
}

}  // namespace pycauset
