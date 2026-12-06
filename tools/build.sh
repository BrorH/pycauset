#!/usr/bin/env bash
# Build the engine and copy it next to the Python package (Linux / macOS).
#
#     tools/build.sh                 # the extension (_pycauset), all cores
#     tools/build.sh all             # every target (the C++ unit tests too, for ctest)
#     JOBS=2 tools/build.sh          # fewer parallel compiles
#
# Sources may be edited while it runs. make rebuilds an object only when its source is newer, so
# a file edited while it was compiling would keep the object of the old text; every source or
# header changed after the build started is therefore touched and built again before the copy.
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD=${BUILD:-build/cpp}
JOBS=${JOBS:-$(nproc)}
TARGET=${1:-_pycauset}
[ "$TARGET" = all ] && target_args=() || target_args=(--target "$TARGET")
stamp=$(mktemp)
trap 'rm -f "$stamp"' EXIT
edited() { find src include -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.def' \) -newer "$stamp"; }
while :; do
    touch "$stamp"
    if ! cmake --build "$BUILD" "${target_args[@]}" -j "$JOBS"; then
        # A failed build still marks what was edited while it ran: an object compiled from the
        # old text is newer than its source, and the next build would keep it.
        mapfile -t changed < <(edited)
        [ ${#changed[@]} -gt 0 ] && touch "${changed[@]}"
        exit 1
    fi
    mapfile -t changed < <(edited)
    [ ${#changed[@]} -eq 0 ] && break
    echo "build.sh: edited during the build, building again: ${changed[*]}"
    touch "${changed[@]}"
done
# One module: the core is linked into it (a separate core library of an older build is removed).
rm -f python/pycauset/libpycauset_core.so
cp "$BUILD"/_pycauset*.so python/pycauset/
# The symbol table (template names, about half the module: the core library was 136 -> 68 MB) is
# not needed to run;
# the build directory keeps the unstripped module for debugging.
if [ "$(uname)" = Darwin ]; then strip -x python/pycauset/*.so; else strip --strip-unneeded python/pycauset/*.so; fi
