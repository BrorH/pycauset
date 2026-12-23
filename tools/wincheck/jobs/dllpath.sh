# Sourced by the C++ test jobs: the test executables link OpenBLAS's DLL, which the build installs
# only in python/pycauset/libs; without it on PATH each one waits on the loader's error box until
# ctest's timeout (run 51301959284: 8 of 10 "Timeout", the 2 header-only tests passed).
export PATH="$(cygpath -u "$1/python/pycauset/libs"):$PATH"
