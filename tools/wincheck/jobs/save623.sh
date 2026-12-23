# PR 623 (save through the shared writer: unbuffered write-through on Windows) old (587's head) vs new,
# benchmarks/save_past_ram.py from 623 in both trees, in turns. Runner numbers: ratios only.
set -u
cp "$NEW/benchmarks/save_past_ram.py" "$OLD/benchmarks/"
st=0
for round in 1 2; do
    for t in "$OLD" "$NEW"; do
        echo "=== round $round: $(cat "$t/BUILT_FROM")"
        (cd "$t" && PYTHONPATH="$t/python" python benchmarks/save_past_ram.py --n 12000 --repeat 3 \
            --dir "$WORK/sv") || st=1
        rm -rf "$WORK/sv"
        (cd "$t" && PYTHONPATH="$t/python" python benchmarks/save_past_ram.py --n 22600 --repeat 2 \
            --dir "$WORK/sv") || st=1
        rm -rf "$WORK/sv"
        (cd "$t" && PYTHONPATH="$t/python" python benchmarks/save_past_ram.py --n 32000 --engine-limit 3G \
            --dir "$WORK/sv") || st=1
        rm -rf "$WORK/sv"
    done
done
exit $st
