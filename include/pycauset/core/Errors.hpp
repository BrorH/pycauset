#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace pycauset {

// An operand of a dtype the operation does not take (a float operand of `&`, a complex matrix
// for a real-only solver): TypeError in Python, as NumPy raises. The translator is registered
// once in src/bindings.cpp. Not an std::invalid_argument, so the ValueError translators of
// the bindings do not catch it.
struct dtype_error : std::logic_error {
    using std::logic_error::logic_error;
};

// A matrix the factorisation cannot take (singular, not positive definite): NumPy's
// numpy.linalg.LinAlgError (a ValueError) in Python, translated in src/bindings.cpp.
struct linalg_error : std::domain_error {
    using std::domain_error::domain_error;
};

// A long kernel stopped because Python has a pending signal (Ctrl-C): the KeyboardInterrupt
// that PyErr_CheckSignals raised goes on, translated in src/bindings.cpp. (The bindings matched
// the message text of a runtime_error.)
struct interrupted : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Storage that cannot be had: the backing disk has too little free space for a file-backed
// object (or the file system refuses the size). MemoryError in Python, as for RAM; translated in
// src/bindings.cpp.
struct storage_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A file read or write that failed or came back short (explicit reads, core/ReadRoute.hpp): the
// bindings raise OSError, with `code` as its errno when the system gave one (0: none).
struct io_error : std::runtime_error {
    explicit io_error(const std::string& what, int code = 0) : std::runtime_error(what), code(code) {}
    int code = 0;
};

// LAPACK's ?gebal / ?lascl reject NaN through xerbla, which prints to stderr and returns an
// "illegal argument": the kernels that call them check first and raise with
// NumPy's message.
inline bool finite_value(double x) { return std::isfinite(x); }
inline bool finite_value(float x) { return std::isfinite(x); }
template <typename R>
bool finite_value(const std::complex<R>& z) {
    return std::isfinite(z.real()) && std::isfinite(z.imag());
}
template <typename T>
void require_finite(const T* p, std::size_t n, const char* numpy_message) {
    for (std::size_t i = 0; i < n; ++i)
        if (!finite_value(p[i])) throw linalg_error(numpy_message);
}

}  // namespace pycauset
