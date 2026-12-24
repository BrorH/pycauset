# PR 737 (LAPACKE *_work imports, column-major ?geev): it compiled (the build step); the compiler
# that built it, then the engine's eigen / QR tests on that build.
set -u
cl 2>&1 | head -1
python -c "import pycauset as pc; print('import ok', pc.__file__)"
PYTHONPATH="$NEW/python" python -m pytest tests/engine -q -p no:cacheprovider -k "eig or qr or geev or heev or syev" 2>&1 | tail -15
