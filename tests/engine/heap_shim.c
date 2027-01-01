// LD_PRELOADed under tests/engine/test_heap_blocks.py: names every block of `heap_watch`'s size and more that the
// engine takes from the C library's heap while it watches. (glibc: the allocator's own names, so nothing here
// allocates before main.)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <stdio.h>
#include <string.h>

extern void* __libc_malloc(size_t);
extern void* __libc_calloc(size_t, size_t);
extern void* __libc_realloc(void*, size_t);
extern void* __libc_memalign(size_t, size_t);

static size_t least;  // 0: not watching
static FILE* out;
static __thread int inside;

void heap_watch(size_t bytes, const char* path) {
    void* warm[1];
    backtrace(warm, 1);  // (its first call loads the unwinder)
    if (!out) out = fopen(path, "a");
    least = bytes;
}

static void note(size_t n) {
    if (!least || n < least || inside) return;
    inside = 1;
    void* at[32];
    const int k = backtrace(at, 32);
    for (int i = 1; i < k; ++i) {  // the first caller that is neither this file nor the C++ library decides whose it is
        Dl_info d;
        if (!dladdr(at[i], &d) || !d.dli_fname) continue;
        if (strstr(d.dli_fname, "heap_shim") || strstr(d.dli_fname, "libstdc++") || strstr(d.dli_fname, "libc.so")) continue;
        if (strstr(d.dli_fname, "_pycauset")) {
            fprintf(out, "%zu bytes from", n);
            for (int j = i; j < k && j < i + 8; ++j)
                if (dladdr(at[j], &d) && d.dli_fname && strstr(d.dli_fname, "_pycauset"))
                    fprintf(out, " %s+0x%lx", d.dli_sname ? d.dli_sname : "?", (unsigned long)((char*)at[j] - (char*)d.dli_fbase));
            fputc('\n', out);
            fflush(out);
        }
        break;
    }
    inside = 0;
}

void* malloc(size_t n) { note(n); return __libc_malloc(n); }
void* calloc(size_t a, size_t b) { note(a * b); return __libc_calloc(a, b); }
void* realloc(void* p, size_t n) { note(n); return __libc_realloc(p, n); }
void* aligned_alloc(size_t a, size_t n) { note(n); return __libc_memalign(a, n); }
int posix_memalign(void** p, size_t a, size_t n) { note(n); *p = __libc_memalign(a, n); return *p ? 0 : 12; }
