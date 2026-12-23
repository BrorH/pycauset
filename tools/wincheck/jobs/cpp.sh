# The C++ unit tests on Windows (CI runs them on Linux only): RangeWriter (#474's sparse-file and
# early-queue paths), the memory governor, the I/O accelerator, Stored, copy-on-write, ...
set -u
source "$WC/tools/wincheck/jobs/dllpath.sh" "$PWD"
ctest --test-dir build/win --output-on-failure --timeout 900
