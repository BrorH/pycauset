# PR 626 vs r2 on a 2 GB NTFS volume: a result on the explicit route while a filler takes the room,
# the same with a transposed (out of order) producer, the mapped route under a full disk, and two
# processes opening results that fit only one between them.
set -u
st=0
vol() { python "$WC/tools/wincheck/vhd.py" create "$WORK/$1.vhdx" $2 $3 > "$OUT/vhd_$1.log" 2>&1 || { cat "$OUT/vhd_$1.log"; exit 1; }; }
unvol() { python "$WC/tools/wincheck/vhd.py" detach "$WORK/$1.vhdx" > /dev/null; rm -f "$WORK/$1.vhdx"; }
for t in "$OLD" "$NEW"; do
    echo; echo "##### $(cat "$t/BUILT_FROM")"
    for s in explicit spill; do
        vol full 2048 V
        python "$WC/tools/wincheck/disk_full2.py" "$t" 'V:\' $s || st=1
        unvol full
    done
    vol full 2048 V
    echo "== mapped route under a full disk, then two processes"
    python "$WC/tools/wincheck/disk_full.py" "$t" 'V:\' "$WORK/saved" || st=1
    unvol full
done
exit $st
