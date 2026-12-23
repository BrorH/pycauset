# Memory creep on Windows (stress seeds 22-24): each seed's sequence twice in one process, private
# bytes after each run and the committed private memory by allocation size (commit_map.py).
set -u
st=0
source "$WC/tools/wincheck/jobs/dllpath.sh" "$NEW"
export PYTHONPATH="$NEW/python"
for s in 22 23 24; do
    echo "=== seed $s"
    python "$WC/tools/wincheck/commit_map.py" $s --steps 250 --n 2000 --limit 32M --refusals-ok \
        --step-timeout 300 --out "$OUT/map$s" || st=1
done
exit $st
