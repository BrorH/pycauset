# Probe G (no build): a sparse 4 GiB file mapped on a 1 GiB NTFS volume, one byte written per page.
set -u
python "$WC/tools/wincheck/vhd.py" create "$WORK/g.vhdx" 1024 G || exit 1
python "$WC/tools/wincheck/probe_g.py" 'G:\'
echo "=== flush_probe.py 8 GiB (audit finding 3c)"; python "$WC/tools/wincheck/flush_probe.py" 8 "$WORK"
