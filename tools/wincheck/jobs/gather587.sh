# PR 587 (gathers through one band writer) vs r2: A.T[p] and A[p] of a float64 n = 40,000 matrix
# (12.8 GB) under a 4 GB engine limit, timed through the flush, bytes written; builds in turns,
# ${1:-3} rounds.
set -u
st=0
for round in $(seq 1 "${1:-3}"); do
    for t in ${OLD:+"$OLD"} "$NEW"; do
        for op in ${OPS:-transposed rows}; do
            echo "=== round $round: $op on $(cat "$t/BUILT_FROM")"
            python "$WC/tools/wincheck/gather_flush.py" "$t" --dir "$WORK/g" --n 40000 --limit 4e9 --op $op || st=1
            rm -rf "$WORK/g"
        done
    done
done
exit $st
