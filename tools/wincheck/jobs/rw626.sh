# PR 626's RangeWriter gtests on Windows (rerun at the head with the test's ".bin" file names): each
# test on its own, so a hang names its test and a failure its line.
set -u
st=0
exe="$NEW/build/win/test_range_writer.exe"
echo "=== test_range_writer on $(cat "$NEW/BUILT_FROM")"
"$exe" --gtest_list_tests
for t in $("$exe" --gtest_list_tests | awk '/^[^ ]/ {s=$1} /^  / {print s $1}'); do
    echo "=== $t"
    timeout 600 "$exe" --gtest_filter="$t" || { echo "FAILED (status $?): $t"; st=1; }
done
exit $st
