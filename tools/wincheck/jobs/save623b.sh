# PR 623's head vs r2 (the audit's finding 2): saves that fit, 1.15 GB and 4 GB, in turns, 2 rounds.
set -u
cp "$NEW/benchmarks/save_past_ram.py" "$OLD/benchmarks/"
st=0
for round in 1 2; do
    for t in "$OLD" "$NEW"; do
        for n in 12000 22600; do
            echo "=== round $round, n = $n: $(cat "$t/BUILT_FROM")"
            (cd "$t" && PYTHONPATH="$t/python" python benchmarks/save_past_ram.py --n $n --repeat 3 --dir "$WORK/sv") || st=1
            rm -rf "$WORK/sv"
        done
    done
done
exit $st
