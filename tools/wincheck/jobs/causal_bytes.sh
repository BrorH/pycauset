# r2: transitive_percolation's causal matrix (a strict bit triangle, rows closed backwards through
# the mapping) under a memory limit, bytes written against its size: n = 120k (0.9 GB, 0.4 GB limit),
# then n = 200k (2.5 GB, 1 GB limit) capped at 40 min.
set -u
st=0
python "$WC/tools/wincheck/causal_bytes.py" "$NEW" --dir "$WORK/cb" --n 120000 --limit 4e8 || st=1
rm -rf "$WORK/cb"
timeout 2400 python "$WC/tools/wincheck/causal_bytes.py" "$NEW" --dir "$WORK/cb" --n 200000 --limit 1e9 || st=1
rm -rf "$WORK/cb"
exit $st
