# PR 626 (sparse backing files) vs r2 on a 2 GB NTFS volume: disk full under a mapped result, and two
# processes opening results that fit only one between them.
set -u
st=0
vol() { python "$WC/tools/wincheck/vhd.py" create "$WORK/$1.vhdx" $2 $3 > "$OUT/vhd_$1.log" 2>&1 || { cat "$OUT/vhd_$1.log"; exit 1; }; }
for t in "$OLD" "$NEW"; do
    vol full 2048 V
    echo "=== disk_full.py on $(cat "$t/BUILT_FROM")"
    python "$WC/tools/wincheck/disk_full.py" "$t" 'V:\' "$WORK/saved" || st=1
    python "$WC/tools/wincheck/vhd.py" detach "$WORK/full.vhdx" > /dev/null; rm -f "$WORK/full.vhdx"
done
exit $st
