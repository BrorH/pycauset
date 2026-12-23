# The revised resident-part test (new's file) on old (before 713: should fail) and new (should pass).
set -u
st=0
T=tests/engine/test_memory_pressure.py
cp "$NEW/$T" "$OLD/tests/engine/test_memory_pressure_new.py"
for t in "$OLD" "$NEW"; do
    f=$T; [ "$t" = "$OLD" ] && f=tests/engine/test_memory_pressure_new.py
    echo "=== $f on $(cat "$t/BUILT_FROM")"
    (cd "$t" && PYTHONPATH="$t/python" python -m pytest -q -p no:cacheprovider -rA \
        "$f::test_a_refused_call_first_gets_back_the_resident_part_of_a_written_operand") || st=1
done
exit $st
