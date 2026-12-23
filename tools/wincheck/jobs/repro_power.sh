# Windows-only "wrong in RAM too" cells of the past-memory column (right on Linux): complex power.
set -u
export PYTHONPATH="$NEW/python;$NEW"
python "$WC/tools/wincheck/repro_power.py" "$NEW"
for c in "power complex128 dense plain" "pow_float complex128 dense plain" "rpow complex128 dense plain" \
         "power complex128 dense T" "det complex64 hermitian plain" "expm float16 dense plain"; do
    echo; python "$WC/tools/wincheck/repro_cell.py" $c
done
