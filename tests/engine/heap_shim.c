// LD_PRELOADed under tests/engine/test_heap_blocks.py: names every block of `heap_watch`'s size and more that the
// engine takes from the C library's heap while it watches, and counts what those blocks hold together. (glibc: the allocator's own names, so nothing here
// allocates before main.)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

extern void* __libc_malloc(size_t);
extern void* __libc_calloc(size_t, size_t);
extern void* __libc_realloc(void*, size_t);
extern void* __libc_memalign(size_t, size_t);
extern void __libc_free(void*);

static size_t least;  // 0: not watching
static FILE* out;
static __thread int inside;

// The watched blocks still held. Few at a time (they are large); a full table is a fault of the test (heap_most).
enum { kSlots = 4096 };
static struct { void* p; size_t n; } held[kSlots];
static int slots;
static size_t live, most;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void* keep(void* p, size_t n, int ours) {
    if (!ours || !p) return p;
    pthread_mutex_lock(&lock);
    int i = 0;
    while (i < slots && held[i].p) ++i;
    if (i == kSlots) most = (size_t)-1;
    else {
        if (i == slots) ++slots;
        held[i].p = p, held[i].n = n;
        live += n;
        if (live > most) most = live;
    }
    pthread_mutex_unlock(&lock);
    return p;
}

static void drop(void* p) {
    if (!p || !slots) return;
    pthread_mutex_lock(&lock);
    for (int i = 0; i < slots; ++i)
        if (held[i].p == p) {
            live -= held[i].n;
            held[i].p = 0;
            break;
        }
    while (slots && !held[slots - 1].p) --slots;
    pthread_mutex_unlock(&lock);
}

// The most the watched blocks held at one time since the last call.
size_t heap_most(void) {
    pthread_mutex_lock(&lock);
    const size_t m = most;
    most = live;
    pthread_mutex_unlock(&lock);
    return m;
}

void heap_watch(size_t bytes, const char* path) {
    void* warm[1];
    backtrace(warm, 1);  // (its first call loads the unwinder)
    if (!out) out = fopen(path, "a");
    least = bytes;
}

static int note(size_t n) {
    if (!least || n < least || inside) return 0;
    int ours = 0;
    inside = 1;
    void* at[32];
    const int k = backtrace(at, 32);
    for (int i = 1; i < k; ++i) {  // the first caller that is neither this file nor the C++ library decides whose it is
        Dl_info d;
        if (!dladdr(at[i], &d) || !d.dli_fname) continue;
        if (strstr(d.dli_fname, "heap_shim") || strstr(d.dli_fname, "libstdc++") || strstr(d.dli_fname, "libc.so")) continue;
        if (strstr(d.dli_fname, "_pycauset")) {
            ours = 1;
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
    return ours;
}

void* malloc(size_t n) { const int o = note(n); return keep(__libc_malloc(n), n, o); }
void* calloc(size_t a, size_t b) { const int o = note(a * b); return keep(__libc_calloc(a, b), a * b, o); }
void* realloc(void* p, size_t n) { const int o = note(n); drop(p); return keep(__libc_realloc(p, n), n, o); }
void* aligned_alloc(size_t a, size_t n) { const int o = note(n); return keep(__libc_memalign(a, n), n, o); }
int posix_memalign(void** p, size_t a, size_t n) { const int o = note(n); *p = keep(__libc_memalign(a, n), n, o); return *p ? 0 : 12; }
void free(void* p) { drop(p); __libc_free(p); }
