# PR 626's head vs r2: A + 1 of an 8.2 GB file under a 2 GB memory limit (the result past the limit,
# in a temporary), the disk's and the process's bytes written against the result's size, in turns.
set -u
st=0
for round in 1 2 3; do
    for t in "$OLD" "$NEW"; do
        echo "=== A + 1 round $round: $(cat "$t/BUILT_FROM")"
        python "$WC/tools/wincheck/add_bytes.py" "$t" --dir "$WORK/ab" --n 32000 --limit 2e9 || st=1
        rm -rf "$WORK/ab"
    done
done
exit $st
