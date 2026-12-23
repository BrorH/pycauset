# No build: the Windows audit's probes (handoff/windows-audit/REPORT.md findings 1 and 3c).
set -u
st=0
for gib in 4 8; do
    echo "=== vdl_probe.py $gib GiB in $WORK"
    python "$WC/tools/wincheck/vdl_probe.py" $gib "$WORK" || st=1
done
echo "=== flush_probe.py 8 GiB"
python "$WC/tools/wincheck/flush_probe.py" 8 "$WORK" || st=1
exit $st
