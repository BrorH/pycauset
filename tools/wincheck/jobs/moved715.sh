# PR 715 (a moved matrix written row by row through the sink) vs r2: 5 points of a 2D sprinkle of
# n = 100k with built bits moved under a 0.4 GB limit, bytes written and rows checked, in turns.
set -u
st=0
for round in 1 2 3; do
    for t in "$OLD" "$NEW"; do
        echo "=== round $round: $(cat "$t/BUILT_FROM")"
        python "$WC/tools/wincheck/moved_bytes.py" "$t" --dir "$WORK/mv" --n 100000 --limit 4e8 --moves 5 || st=1
        rm -rf "$WORK/mv"
    done
done
exit $st
