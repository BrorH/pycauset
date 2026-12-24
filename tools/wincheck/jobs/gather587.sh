# PR 587: A.T[p] (a transposed float64 file gathered by a permutation) at n = 40,000 under a 4 GB engine limit,
# timed through pycauset._native._write_behind_flush_now(), new's gather_past_ram.py in both trees, in turns.
set -u
st=0
for t in "$OLD" "$NEW"; do
    python - "$NEW/benchmarks/gather_past_ram.py" "$t/benchmarks/gather_past_ram_flush.py" <<'PY'
import sys
s = open(sys.argv[1]).read()
a = "            r = calls[name]()\n"
assert a in s
s = s.replace(a, a + "            pc._native._write_behind_flush_now()  # (wincheck: timed through the flush)\n")
s = s.replace('Run("gather_past_ram"', 'Run("gather_past_ram_flush"')
open(sys.argv[2], "w").write(s)
PY
done
for round in 1 2; do
    for t in "$OLD" "$NEW"; do
        echo "=== round $round: $(cat "$t/BUILT_FROM")"
        (cd "$t" && PYTHONPATH="$t/python" python benchmarks/gather_past_ram_flush.py --n 40000 --engine-limit 4G \
            --ops transposed rows --dir "$WORK/g") || st=1
        rm -rf "$WORK/g"
    done
done
exit $st
