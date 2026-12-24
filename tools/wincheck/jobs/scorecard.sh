# The scorecard (FINISH_R2_WEEK.md section 4, residency.py's `scorecard` group) past the runner's RAM:
# n = 54,000 (a 23 GB float64 file on 16 GB RAM, 1.46x), OLD (84da1db, the week's start) then NEW
# (r2), the measurements named in the arguments only, each in a fresh process (residency.py).
# Each build makes its own files in its own directory (84da1db reads format revisions 1-2 only).
set -u
st=0
for t in "$OLD" "$NEW"; do
    echo "=== scorecard on $(cat "$t/BUILT_FROM"): $*"
    python "$NEW/benchmarks/residency.py" --dir "$WORK/sc_$(basename "$t")" --python "$t/python" --guard-each 2048 \
        --timeout 1500 --n 54000 --cases scorecard --only "$@" || st=1
    rm -rf "$WORK/sc_$(basename "$t")"
done
exit $st
