# PR 695 (the closure's rows through the sink) vs 626's head: benchmarks/causal_write.py from 695's
# tree, fresh processes in turns, then 695's C++ RangeWriter tests (ReadBackSeesEveryPutPiece).
set -u
st=0
source "$WC/tools/wincheck/jobs/dllpath.sh" "$NEW"
python benchmarks/causal_write.py --trees "$OLD" "$NEW" --labels old new --n 120000 200000 \
    --limit 4e8 1e9 --rounds 2 --dir "$WORK/cb" || st=1
rm -rf "$WORK/cb"
ctest --test-dir "$NEW/build/win" -R RangeWriterTests --output-on-failure --timeout 600 || st=1
"$NEW/build/win/test_range_writer.exe" --gtest_filter='*ReadBackSeesEveryPutPiece*' || st=1
exit $st
