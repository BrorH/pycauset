# PR 720 vs r2 with the tiled GEMM's copy / block timers (probe branches, not for landing): A @ A at
# n = 40,000 once each (old then new), the probe's log lines printed. --no-record: probe builds.
set -u
st=0
for t in "$OLD" "$NEW"; do
    echo "=== A @ A (probe) on $(cat "$t/BUILT_FROM")"
    export PYC_TILED_LOG="$WORK/tiled_$(basename "$t").log"
    python "$NEW/benchmarks/residency.py" --dir "$WORK/mm" --python "$t/python" --guard-each 2048 \
        --timeout 6000 --n 40000 --cases scorecard_pc --only "3:A@A" --no-record || st=1
    rm -rf "$WORK/mm"
    echo "--- probe log ($t):"; cat "$PYC_TILED_LOG" || echo "(no log)"
    cp "$PYC_TILED_LOG" "$OUT/" 2>/dev/null
done
exit $st
