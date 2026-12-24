# pc.save through the shared writer (PR 623, io::Stored) on NEW: a 1.0 GB save (n = 11,180) x 3 and a
# 10.0 GB save (n = 35,355) x 2, both inside the runner's 16 GB RAM; bytes written against the file size.
set -u
st=0
for n in 11180 35355; do
    echo "=== n = $n: $(cat "$NEW/BUILT_FROM")"
    PYTHONPATH="$NEW/python" python benchmarks/save_past_ram.py --n $n --repeat $([ $n = 11180 ] && echo 3 || echo 2) --dir "$WORK/sv" || st=1
    ls -l "$WORK/sv" || true
    rm -rf "$WORK/sv"
done
exit $st
