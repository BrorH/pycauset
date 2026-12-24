# The scorecard (FINISH_R2_WEEK.md section 4, residency.py's `scorecard` group) past the runner's RAM:
# n = 54,000 (a 23 GB float64 file on 16 GB RAM, 1.46x), NEW (r2) only: the week's start build
# (84da1db) can't map its operand on the runner ("Failed to map view of file"), so there is no old side.
# The measurements named in the arguments only, each in a fresh process; SC_TIMEOUT seconds each.
set -u
echo "=== scorecard on $(cat "$NEW/BUILT_FROM"): $*"
python "$NEW/benchmarks/residency.py" --dir "$WORK/sc_new" --python "$NEW/python" --guard-each 2048 \
    --timeout "${SC_TIMEOUT:-1500}" --n 54000 --cases scorecard --only "$@"
