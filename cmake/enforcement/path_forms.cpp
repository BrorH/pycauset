// Control (must compile): the forms a compiler is given a file's path in (Keys.hpp, granted_in),
// each resolved to the same file of the repository, and the look-alikes that are not.
#include "pycauset/core/Keys.hpp"

namespace {
using pycauset::key::detail::granted_in;
// Absolute (Makefiles), and a layer header found through the include directory.
static_assert(granted_in("/r", "/r/build/cpp", "/r/src/core/Stored.cpp"));
static_assert(granted_in("/r", "/r/build/cpp", "/r/include/pycauset/math/Access.hpp"));
// Relative to the build directory (Ninja with the build inside the tree; ccache's base_dir, also
// from a build outside it).
static_assert(granted_in("/r", "/r/build/ci", "../../src/core/Stored.cpp"));
static_assert(granted_in("/r", "/r/build/ci", "../../include/pycauset/matrix/DenseMatrix.hpp"));
static_assert(granted_in("/w/r", "/tmp/b", "../../w/r/src/core/Stored.cpp"));
// Relative to the root (a prefix map that writes the root as ".").
static_assert(granted_in("/r", "/elsewhere/b", "./src/core/Stored.cpp"));
static_assert(granted_in("/r", "/elsewhere/b", "src/core/Stored.cpp"));
// A trailing separator on the root, doubled separators.
static_assert(granted_in("/r/", "/r/b", "/r//src/core/Stored.cpp"));

// Not a layer file.
static_assert(!granted_in("/r", "/r/build/cpp", "/r/src/math/NewKernel.cpp"));
static_assert(!granted_in("/r", "/r/build/ci", "../../src/math/NewKernel.cpp"));
static_assert(!granted_in("/r", "/r/build/cpp", "/r/include/pycauset/math/Access.hpp.cpp"));
static_assert(!granted_in("/r", "/r/build/cpp", "/r/include/pycauset/math/Access"));
// A layer's path below another directory, a root or a directory whose name only begins like the
// real one, a path that leaves the layer's directory again.
static_assert(!granted_in("/r", "/r/build/cpp", "/r/cmake/enforcement/root/src/core/x.cpp"));
static_assert(!granted_in("/r", "/r/build/ci", "../../third_party/src/core/x.cpp"));
static_assert(!granted_in("/r", "/r/build/cpp", "/rr/src/core/x.cpp"));
static_assert(!granted_in("/r", "/r/build/cpp", "/r/src/core_extra/x.cpp"));
static_assert(!granted_in("/r", "/r/build/cpp", "/r/src/core/../math/NewKernel.cpp"));
static_assert(!granted_in("/r", "/r/build/cpp", "/other/src/core/x.cpp"));
static_assert(!granted_in("/r", "/r/build/cpp", "/src/core/x.cpp"));
// A generated file of the build directory is not the repository's.
static_assert(!granted_in("/r", "/r/build/cpp", "/r/build/cpp/src/core/x.cpp"));


// The scratch key's grants (the buffer pool's raw blocks): core only, in the same three forms; the
// storage classes' directories, granted the write key, are not granted this one.
using pycauset::key::detail::kScratchGrants;
static_assert(granted_in("/r", "/r/build/cpp", "/r/src/core/Stored.cpp", kScratchGrants));
static_assert(granted_in("/r", "/r/build/ci", "../../include/pycauset/core/BufferPool.hpp", kScratchGrants));
static_assert(granted_in("/r", "/elsewhere/b", "src/core/RangeWriter.cpp", kScratchGrants));
static_assert(!granted_in("/r", "/r/build/cpp", "/r/include/pycauset/matrix/DenseMatrix.hpp", kScratchGrants));
static_assert(!granted_in("/r", "/r/build/cpp", "/r/src/math/Gather.cpp", kScratchGrants));
static_assert(!granted_in("/r", "/r/build/cpp", "/r/include/pycauset/math/Access.hpp", kScratchGrants));
#ifdef _WIN32
// A drive, either separator, any case (/FC writes the path in lower case).
static_assert(granted_in("C:/Work/R", "C:/Work/R/build", "c:\\work\\r\\src\\core\\stored.cpp"));
static_assert(granted_in("C:/Work/R", "C:/Work/R/build", "..\\src\\core\\Stored.cpp"));
static_assert(!granted_in("C:/Work/R", "C:/Work/R/build", "d:\\work\\r\\src\\core\\stored.cpp"));
static_assert(!granted_in("C:/Work/R", "C:/Work/R/build", "c:\\work\\r\\src\\math\\new.cpp"));
#else
// A case-sensitive file system: another case is another directory.
static_assert(!granted_in("/r", "/r/build/cpp", "/r/src/Core/x.cpp"));
#endif
}  // namespace
