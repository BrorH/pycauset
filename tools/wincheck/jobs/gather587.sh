# PR 587 (gathers through one band writer) vs r2: A.T[p] (and A[p] once each) of a float64
# n = 40,000 matrix (12.8 GB) under a 4 GB engine limit, timed through the flush, bytes written, in turns.
set -u
st=0
for round in 1 2 3; do
    for t in "$OLD" "$NEW"; do
        echo "=== round $round: A.T[p] on $(cat "$t/BUILT_FROM")"
        python "$WC/tools/wincheck/gather_flush.py" "$t" --dir "$WORK/g" --n 40000 --limit 4e9 || st=1
        rm -rf "$WORK/g"
    done
done
for t in "$OLD" "$NEW"; do
    echo "=== A[p] on $(cat "$t/BUILT_FROM")"
    python "$WC/tools/wincheck/gather_flush.py" "$t" --dir "$WORK/g" --n 40000 --limit 4e9 --op rows || st=1
    rm -rf "$WORK/g"
done
exit $st
