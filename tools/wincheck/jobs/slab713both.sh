# The revised resident-part test (new's file) on old (before 713: should fail) and new (should pass).
# The job is green when both expectations hold.
set -u
st=0
T=tests/engine/test_memory_pressure.py
cp "$NEW/$T" "$OLD/tests/engine/test_memory_pressure_new.py"
for t in "$OLD" "$NEW"; do
    f=$T; [ "$t" = "$OLD" ] && f=tests/engine/test_memory_pressure_new.py
    echo "=== $f on $(cat "$t/BUILT_FROM")"
    (cd "$t" && PYTHONPATH="$t/python" python -m pytest -q -p no:cacheprovider -rA \
        "$f::test_a_refused_call_first_gets_back_the_resident_part_of_a_written_operand")
    r=$?
    if [ "$t" = "$OLD" ]; then [ $r -ne 0 ] || { echo "UNEXPECTED: passes on old"; st=1; }
    else [ $r -eq 0 ] || { echo "UNEXPECTED: fails on new"; st=1; }; fi
done
[ $st -eq 0 ] && echo "RESULT: fails on old, passes on new, as expected"
exit $st
