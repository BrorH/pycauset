# PR 542 on Windows: a fill right after the file was written through its mapping (copy on write,
# A.copy(), NumPy import, unpickle), explicit writes forced / auto / off: the values in every mode,
# and the explicit-writes test of a fill over a storage written through its mapping.
set -u
st=0
source "$WC/tools/wincheck/jobs/dllpath.sh" "$NEW"
PYTHONPATH="$NEW/python" python "$WC/tools/wincheck/fill_after_map.py" | tee "$OUT/fill.txt" || st=1
grep -q WRONG "$OUT/fill.txt" && st=1
PYTHONPATH="$NEW/python" python -m pytest -q -p no:cacheprovider -rA \
    "tests/engine/test_explicit_writes.py::test_a_fill_takes_the_explicit_route_only_over_a_storage_never_written_through_its_mapping" || st=1
exit $st
