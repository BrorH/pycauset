# PR 626 (8a7f9a51) vs r2: the C++ RangeWriter tests, the VHDX disk-full checks, A + 1 past the RAM
# with the disk's bytes written, old and new in turns.
set -u
st=0
echo "=== test_range_writer on $(cat "$NEW/BUILT_FROM")"
"$NEW/build/win/test_range_writer.exe" || st=1
echo "=== all C++ unit tests (new)"
ctest --test-dir "$NEW/build/win" --output-on-failure --timeout 900 || st=1
bash "$WC/tools/wincheck/jobs/diskfull.sh" || st=1
for round in 1 2; do
    for t in "$OLD" "$NEW"; do
        echo "=== A + 1 round $round: $(cat "$t/BUILT_FROM")"
        python "$WC/tools/wincheck/add_bytes.py" "$t" --dir "$WORK/ab" --n 48000 || st=1
        rm -rf "$WORK/ab"
    done
done
exit $st
