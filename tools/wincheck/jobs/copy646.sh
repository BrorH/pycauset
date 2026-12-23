# PR 646 (byte copies through the sink) vs r2: load_npy(mmap_mode=None) and A.copy() of an 8.2 GB
# float64 file under a 2 GB memory limit, seconds and bytes written (disk, process, explicit), in turns.
set -u
st=0
for round in 1 2; do
    for op in load_npy copy; do
        for t in "$OLD" "$NEW"; do
            echo "=== $op round $round: $(cat "$t/BUILT_FROM")"
            python "$WC/tools/wincheck/add_bytes.py" "$t" --dir "$WORK/ab" --n 32000 --limit 2e9 --op $op || st=1
            rm -rf "$WORK/ab"
        done
    done
done
exit $st
