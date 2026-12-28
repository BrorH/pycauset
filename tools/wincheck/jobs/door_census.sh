#!/usr/bin/env bash
# The Windows half of the door census (door_census.py). $NEW: a built tree of the commit (it gives the MSVC environment).
set -euo pipefail
root=$WORK/census; mkdir -p "$root/plain" "$root/t"
for d in src include; do cp -r "$NEW/$d" "$root/plain/$d"; cp -r "$NEW/$d" "$root/t/$d"; done
cp "$NEW/CMakeLists.txt" "$root/t/"; cp -r "$NEW/python" "$NEW/cmake" "$NEW/tests" "$NEW/tools" "$root/t/" 2>/dev/null || true
cd "$root/t"
cmake -S . -B build/census -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -Dpybind11_DIR="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')" > configure.log 2>&1 || { tail -40 configure.log; exit 1; }
python "$WC/tools/wincheck/jobs/door_census.py" . "$WC/tools/wincheck/jobs/door_census_doors.tsv" "$OUT/census"
