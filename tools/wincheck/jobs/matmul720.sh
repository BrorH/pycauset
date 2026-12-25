# PR 720 (A @ A past RAM writes its result once) vs r2: residency.py's scorecard_pc "3:A@A" at
# n = 40,000 (a 12.8 GB operand and a 12.8 GB result on 16 GB RAM), device bytes written and read,
# builds alternated; a second round only while the job has time for it.
set -u
st=0; t0=$SECONDS
for round in 1 2; do
    [ $round -eq 2 ] && [ $((SECONDS - t0)) -gt 9000 ] && { echo "no time for round 2"; break; }
    for t in "$NEW" "$OLD"; do
        echo "=== round $round: A @ A on $(cat "$t/BUILT_FROM")"
        python "$NEW/benchmarks/residency.py" --dir "$WORK/mm" --python "$t/python" --guard-each 2048 \
            --timeout 6000 --n 40000 --cases scorecard_pc --only "3:A@A" || st=1
    done
done
exit $st
