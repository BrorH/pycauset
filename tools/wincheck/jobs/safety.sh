# Save crash safety (TerminateProcess mid-save), the memory reading, the explicit vs mapped I/O
# routes at scale, the persistence and I/O test files, and the research workflows past the limit.
set -u
st=0
run() { echo; echo "=== $*"; "$@" || { echo "=== FAILED: $*"; st=1; }; }
run python "$WC/tools/wincheck/kill_save.py" "$NEW" --dir "$WORK/ks" --n 16000 --trials 12
rm -rf "$WORK/ks"
run python "$WC/tools/wincheck/mem_reading.py" "$NEW" --dir "$WORK/mr"
rm -rf "$WORK/mr"
run python "$WC/tools/wincheck/io_routes.py" "$NEW" --dir "$WORK/io"
rm -rf "$WORK/io"
export PYTHONPATH="$NEW/python;$NEW"
run env PYCAUSET_LONG=1 python -m pytest -q -p no:cacheprovider -rfEs tests/engine/test_memory_pressure.py \
    tests/engine/test_explicit_writes.py tests/engine/test_explicit_reads.py tests/scale/test_explicit_reads_scale.py \
    tests/engine/test_save_files.py tests/engine/test_save_fidelity.py tests/engine/test_save_write.py \
    tests/engine/test_save_pending.py tests/engine/test_persistence.py tests/engine/test_regress_persistence_process.py
run python benchmarks/wf_win.py --repo "$NEW" --dir "$WORK/wf" --out "$OUT/wf" 
exit $st
