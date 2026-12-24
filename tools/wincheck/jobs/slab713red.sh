# PR 713's new memory-pressure test on r2 before the fix (old): it should fail there. Test only.
set -u
T=tests/engine/test_memory_pressure.py
cp "$NEW/$T" "$OLD/tests/engine/test_memory_pressure_new.py"
echo "=== test_a_refused_call_first_gets_back_the_resident_part_of_a_written_operand on $(cat "$OLD/BUILT_FROM")"
cd "$OLD" && PYTHONPATH="$OLD/python" python -m pytest -q -p no:cacheprovider -rA \
    "tests/engine/test_memory_pressure_new.py::test_a_refused_call_first_gets_back_the_resident_part_of_a_written_operand"
