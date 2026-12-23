# Windows: tests/stress/sequences.py with its backing directory on a 1 GB NTFS VHD that fills,
# under a memory limit; one pass with each seed SIGKILLed (TerminateProcess) at a random moment,
# one pass run to the end. Findings: findings.md ("disk space kept after exit", "files left in the
# backing directory", "disk space unexplained", any error other than a clean disk refusal, wrong).
# For tools/wincheck (branch claude/project-thread-5f70qu): jobs/stress_disk.sh, with "new" = the
# head of claude/project-thread-znhyge (PR 630: the driver; r2 0b18351 merged in).
set -u
st=0
python -m pip install -q psutil
python "$WC/tools/wincheck/vhd.py" create "$WORK/stress.vhdx" 1024 V > "$OUT/vhd.log" 2>&1 || { cat "$OUT/vhd.log"; exit 1; }
cd "$NEW"
export PYTHONPATH="$NEW/python"  # (run 51323946665: "No module named pycauset")
python -m tests.stress.sequences run 0:12 --steps 400 --n 2000 --limit 32M --volume 'V:\' \
    --kill-after 2:30 --step-timeout 300 --refusals-ok --out "$OUT/killed" || st=1
python -m tests.stress.sequences run 20:26 --steps 250 --n 2000 --limit 32M --volume 'V:\' \
    --step-timeout 300 --refusals-ok --out "$OUT/full" || st=1
cat "$OUT/killed/findings.md" "$OUT/full/findings.md"
python - <<'PY'
import shutil; u = shutil.disk_usage("V:\\"); print(f"V: at the end: {u.used >> 20} MiB used of {u.total >> 20}")
PY
cd "$WC"; python "$WC/tools/wincheck/vhd.py" detach "$WORK/stress.vhdx" > /dev/null
exit $st
