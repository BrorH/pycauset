# Disk space that stays taken after a process ends, on a 4 GB NTFS VHD (V:): sparse and plain,
# POSIX-deleted and named files, mapped writes past the volume's room (in-page error deaths).
# After the cases: chkdsk V: (read-only), then a detach / re-attach and the free space again.
set -u
python "$WC/tools/wincheck/vhd.py" create "$WORK/full.vhdx" 4096 V > "$OUT/vhd.log" 2>&1 || { cat "$OUT/vhd.log"; exit 1; }
fsutil volume diskfree V:
export LEAK_WAIT=90
python "$WC/tools/wincheck/disk_leak.py" 'V:\leak' 1 posix-smap-close posix-smap-kill named-smap-close
python "$WC/tools/wincheck/disk_leak.py" 'V:\leak' 6 posix-smap-full named-smap-full posix-smap-full posix-smap-full
cp "$OUT/disk_leak.json" "$OUT/disk_leak_full.json" 2>/dev/null
echo "== visible files on V:"; cmd //c "dir /s /a V:\\" | tail -n 4
fsutil volume diskfree V:
fsutil fsinfo ntfsinfo V: | grep -i -E "reserv|free"
echo "== chkdsk V: (read-only)"; chkdsk V: | tail -n 25
python "$WC/tools/wincheck/vhd.py" detach "$WORK/full.vhdx" > /dev/null
cat > "$WORK/reattach.txt" <<EOD
select vdisk file="$(cygpath -w "$WORK/full.vhdx")"
attach vdisk
EOD
diskpart //s "$(cygpath -w "$WORK/reattach.txt")" | tail -n 3; sleep 5
echo "== after re-attach"; fsutil volume diskfree V:
