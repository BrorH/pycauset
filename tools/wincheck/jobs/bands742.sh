# PR 742 (one band rule, supersedes 592) and r2: test_file_bands.py and test_memory_pressure.py on
# both; then 592's own test_file_bands.py (as of 265a5dfa: the previous result kept alive while the
# next bound is checked, the scenario that failed on Windows) on both.
set -u
st=0
for t in "$OLD" "$NEW"; do
    echo "=== $(cat "$t/BUILT_FROM")"
    (cd "$t" && PYTHONPATH="$t/python" python -m pytest -q -p no:cacheprovider -rA \
        tests/engine/test_file_bands.py tests/engine/test_memory_pressure.py 2>&1 | tail -40) || st=1
    cp "$WC/tools/wincheck/jobs/test_file_bands_592.py" "$t/tests/engine/test_file_bands_592.py"
    echo "--- 592's test (265a5dfa) on $(cat "$t/BUILT_FROM" | cut -c1-12)"
    (cd "$t" && PYTHONPATH="$t/python" python -m pytest -q -p no:cacheprovider -rA \
        tests/engine/test_file_bands_592.py 2>&1 | tail -60)
done
exit $st
