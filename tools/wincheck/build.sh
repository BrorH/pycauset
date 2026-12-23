#!/usr/bin/env bash
# Build one commit of the engine into its own tree (tools/wincheck/README.md).
#     build.sh REF DIR [tests]
# REF: a commit, branch or tag (fetched from origin when not already here). DIR gets a worktree of
# REF with python/pycauset/_pycauset.pyd and the OpenBLAS DLL installed in it. "tests": the C++ unit
# tests too (BUILD_TESTS=ON, every target; ctest --test-dir DIR/build/win runs them).
set -euo pipefail
ref=$1; dir=$2; tests=${3:-}
cd "$WC"
if ! sha=$(git rev-parse --verify -q "$ref^{commit}"); then
    git fetch -q origin "$ref"
    sha=$(git rev-parse FETCH_HEAD)
fi
git worktree add -f --detach "$dir" "$sha" >/dev/null
echo "$ref = $sha ($(git log -1 --format=%s "$sha"))" | tee "$dir/BUILT_FROM"
cd "$dir"
args=(-S . -B build/win -G Ninja -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_CXX_COMPILER_LAUNCHER=sccache -DCMAKE_C_COMPILER_LAUNCHER=sccache
      -Dpybind11_DIR="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')")
[ "$tests" = tests ] && args+=(-DBUILD_TESTS=ON)
cmake "${args[@]}" > build-configure.log 2>&1 || { cat build-configure.log; exit 1; }
start=$(date +%s)
if [ "$tests" = tests ]; then cmake --build build/win -j 4; else cmake --build build/win --target _pycauset -j 4; fi
cmake --install build/win --prefix python > /dev/null
echo "built in $(( $(date +%s) - start )) s"
PYTHONPATH=python python -c "import pycauset as pc, sys; print('import ok', pc.__file__)"
