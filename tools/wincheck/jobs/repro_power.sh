# Windows-only "wrong in RAM too" cells of the past-memory column (right on Linux): complex power.
set -u
export PYTHONPATH="$NEW/python;$NEW"
python "$WC/tools/wincheck/repro_power.py" "$NEW"
for c in "power complex_float64 dense plain" "pow_float complex_float64 dense plain" "rpow complex_float64 dense plain" \
         "power complex_float64 dense T" "det complex_float32 hermitian plain" "expm float16 dense plain"; do
    echo; python "$WC/tools/wincheck/repro_cell.py" $c
done
