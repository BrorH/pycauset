# PR 626's RangeWriter gtests on Windows, each test on its own (a hang names its test, a failure its
# line), then every C++ unit test; VHDX=1: the VHDX disk-full checks too (jobs/diskfull.sh, old vs new).
set -u
source "$WC/tools/wincheck/jobs/dllpath.sh" "$NEW"
st=0
exe="$NEW/build/win/test_range_writer.exe"
echo "=== test_range_writer on $(cat "$NEW/BUILT_FROM")"
"$exe" --gtest_list_tests
for t in $("$exe" --gtest_list_tests | awk '/^[^ ]/ {s=$1} /^  / {print s $1}'); do
    echo "=== $t"
    timeout 600 "$exe" --gtest_filter="$t" || { echo "FAILED (status $?): $t"; st=1; }
done
echo "=== all C++ unit tests"
ctest --test-dir "$NEW/build/win" --output-on-failure --timeout 600 || st=1
[ "${VHDX:-}" = 1 ] && { bash "$WC/tools/wincheck/jobs/diskfull.sh" || st=1; }
exit $st
