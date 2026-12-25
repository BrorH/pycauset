# PR 713 (slab refusals on Windows) vs r2: its new memory-pressure test on both trees (new's test file
# copied into old: it should fail there), then linalg_past_ram.py at n = 16,000 under 1 GB, in turns.
set -u
st=0
T=tests/engine/test_memory_pressure.py
cp "$NEW/$T" "$OLD/tests/engine/test_memory_pressure_new.py"  # (a .py.new.py name does not import)
for t in "$OLD" "$NEW"; do
    f=$T; [ "$t" = "$OLD" ] && f=tests/engine/test_memory_pressure_new.py
    echo "=== $f::test_a_refused_call_first_gets_back_the_resident_part_of_a_written_operand on $(cat "$t/BUILT_FROM")"
    (cd "$t" && PYTHONPATH="$t/python" python -m pytest -q -p no:cacheprovider -rA \
        "$f::test_a_refused_call_first_gets_back_the_resident_part_of_a_written_operand") || st=1
done
cp "$NEW/benchmarks/linalg_past_ram.py" "$OLD/benchmarks/"
for round in 1 2; do
    for t in "$OLD" "$NEW"; do
        echo "=== linalg_past_ram.py round $round: $(cat "$t/BUILT_FROM")"
        (cd "$t" && PYTHONPATH="$t/python" python benchmarks/linalg_past_ram.py --n 16000 --engine-limit 1G \
            --ops solve slogdet cholesky --dir "$WORK/la") || st=1
        rm -rf "$WORK/la"
    done
done
exit $st
