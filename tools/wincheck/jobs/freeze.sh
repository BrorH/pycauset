# PR 529's freeze scenarios, old (before 529) vs new (529): A + A.T and A.T.copy() past the RAM with a
# writer beside them, then the memory-safety suite (sprinkle past the RAM, alone and with a balloon).
set -u
st=0
for t in "$NEW" "$OLD"; do
    echo "=== freeze.py on $(cat "$t/BUILT_FROM")"
    python "$WC/tools/wincheck/freeze.py" "$t" --dir "$WORK/fz" || st=1
    rm -rf "$WORK/fz"
done
for t in "$NEW" "$OLD"; do
    echo "=== memory-safety suite on $(cat "$t/BUILT_FROM")"
    (cd "$t" && PYCAUSET_LONG=1 PYCAUSET_MEMTEST_DIR="$WORK/ms" PYTHONPATH="$t/python;$t" \
        python -m pytest -q -p no:cacheprovider -rA -s tests/scale/test_memory_safety.py) || st=1
    rm -rf "$WORK/ms"
done
exit $st
