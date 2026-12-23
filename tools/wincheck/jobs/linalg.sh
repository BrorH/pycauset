# The slab linear-algebra stack (555, 507, 606, 644) on Windows: old (r2 before 555) vs new,
# benchmarks/linalg_past_ram.py (new's copy in both trees) at n = 16,000 under a 1 GB engine limit
# and n = 24,000 under 3 GB, in turns. Runner numbers: ratios only; the rows go to the db.
set -u
cp "$NEW/benchmarks/linalg_past_ram.py" "$OLD/benchmarks/"
st=0
for cfg in "16000 1G" "24000 3G"; do
    set -- $cfg
    for t in "$OLD" "$NEW"; do
        echo "=== n = $1, engine limit $2: $(cat "$t/BUILT_FROM")"
        (cd "$t" && PYTHONPATH="$t/python" python benchmarks/linalg_past_ram.py --ops solve slogdet cholesky \
            --n "$1" --engine-limit "$2" --dir "$WORK/la") || st=1
        rm -rf "$WORK/la"
    done
done
exit $st
