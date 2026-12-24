# PR 623's head vs its base (PR 587's branch), as asked by its thread: n = 12000 (1.15 GB, fits) x 4,
# and n = 48000 (18.4 GB, past the runner's 16 GB) x 2, old and new in turns, two rounds.
set -u
cp "$NEW/benchmarks/save_past_ram.py" "$OLD/benchmarks/"
st=0
for round in 1 2; do
    for t in "$OLD" "$NEW"; do
        echo "=== round $round: $(cat "$t/BUILT_FROM")"
        (cd "$t" && PYTHONPATH="$t/python" python benchmarks/save_past_ram.py --n 12000 --repeat 4 --dir "$WORK/sv") || st=1
        rm -rf "$WORK/sv"
        (cd "$t" && PYTHONPATH="$t/python" python benchmarks/save_past_ram.py --n 48000 --repeat 2 --dir "$WORK/sv") || st=1
        rm -rf "$WORK/sv"
    done
done
exit $st
