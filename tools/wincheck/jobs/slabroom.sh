# Slab refusals on Windows (case a: n = 16,000 under a 1 GB engine limit): the room and claims before
# each call (--show-room), then the same with --no-resident. Diagnostics from the tree's own script.
set -u
st=0
for extra in "" "--no-resident"; do
    echo "=== linalg_past_ram.py --show-room $extra"
    PYTHONPATH="$NEW/python" python benchmarks/linalg_past_ram.py --n 16000 --engine-limit 1G \
        --ops solve slogdet cholesky --show-room $extra --dir "$WORK/la" || st=1
    rm -rf "$WORK/la"
done
exit $st
