"""Regression tests of storage and the process: save / load, pickling, backing files, memory, threads, Ctrl-C."""
from __future__ import annotations

import os
import re
import sys
import time
import warnings

import pycauset as pc

import numpy as np
import pytest

from tests.conftest import pinned_room, requires_lazy, to_np
from tests.engine._own_memory import own_memory_env
from tests.engine._regress import native

_d2 = pc.spacetime.MinkowskiDiamond(2)  # the region of the sprinkles here

_BLAS_IN_A_THREAD = """
import os, sys, threading, time
import numpy as np
import pycauset as pc
A = pc.matrix(np.random.default_rng(0).standard_normal((600, 600)) + 600 * np.eye(600))
b = pc.matrix(np.ones((600, 1)))
stop = False
def loop(solve):
    while not stop:
        pc.solve(A, b) if solve else A @ A
threads = [threading.Thread(target=loop, args=(i % 2 == 0,), daemon=True) for i in range(3)]
for t in threads:
    t.start()
time.sleep(0.2)
"""


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="POSIX fork")
def test_3_4_C2_parallel_kernels_run_after_fork():
    """Review 3.4 C-2: a forked child inherited the pool without its threads, so the first
    parallel kernel waited forever (multiprocessing's fork start method)."""
    import os
    import signal

    big = pc.matrix(np.ones((1024, 1024)))
    _ = big + big  # the parent's pool exists
    pid = os.fork()
    if pid == 0:  # child: a hang ends in SIGALRM, an error in exit status 2
        signal.alarm(20)
        try:
            ok = float(np.asarray(big + big)[3, 4]) == 2.0
            u = pc.vector(np.ones(5000, bool))
            ok = ok and pc.dot(u, u) == 5000
            os._exit(0 if ok else 1)
        except BaseException:
            os._exit(2)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status


def test_6_6_import_writes_every_element_without_zeroing():
    """pc.matrix(ndarray) no longer zeroes its storage before the copy (0.8x NumPy's
    copy at 1024^2, now ~2x). Storage reused from freed results must never show through, for
    every dtype and layout; bool keeps zeroed storage (packed rows may leave stride padding)."""
    rng = np.random.default_rng(3)
    for _ in range(3):  # leave garbage in the allocator's free blocks
        junk = [pc.matrix(np.full((300, 300), 7.0)) for _ in range(4)]
        del junk
    for dt in (np.float64, np.float32, np.int8, np.uint16, np.int64, np.complex128, np.float16):
        a = (rng.standard_normal((300, 300)) * 50).astype(dt)
        for x in (a, a.T, a[::2, ::3], np.asfortranarray(a)):
            np.testing.assert_array_equal(np.asarray(pc.matrix(x)), x)
        v = a[0]
        np.testing.assert_array_equal(np.asarray(pc.vector(v)), v)
    b = rng.random((5, 70)) < 0.5
    m = pc.matrix(b)
    assert pc.sum(m) == b.sum() and int(pc.sum(m @ m.T)) == int((b.astype(int) @ b.T.astype(int)).sum())


def test_6_6_large_ram_objects_ask_for_huge_pages():
    """RAM objects of 32 MiB and more (a fresh mapping each time) are marked
    MADV_HUGEPAGE, as NumPy marks its arrays: writing one faults per 2 MiB, not per 4 KiB."""
    import sys
    from pathlib import Path

    thp = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    if not sys.platform.startswith("linux") or not thp.exists() or "[never]" in thp.read_text():
        pytest.skip("no transparent huge pages here")

    def huge_kb():
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            if line.startswith("AnonHugePages:"):
                return int(line.split()[1])
        return 0

    before = huge_kb()
    m = pc.ones((4096, 4096))  # 128 MiB, written by PyCauset (no NumPy array involved)
    after = huge_kb()
    assert m[4095, 4095] == 1.0
    assert after - before >= 32 * 1024, (before, after)


def test_3_4_C6_blas_threads_follow_the_budget():
    """Review 3.4 C-6: every float64 GEMM raised OpenBLAS to all hardware threads, even with
    OPENBLAS_NUM_THREADS=1, and set_num_threads did not reach BLAS. (The engine's OpenBLAS is
    scipy-openblas64: its thread count is read through that library.)"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import ctypes, numpy as np, pycauset as pc\n"
        "blas = ctypes.CDLL(pc._native._blas_info()['path'])\n"
        "get = blas.scipy_openblas_get_num_threads64_\n"
        "a = pc.matrix(np.ones((300, 300)))\n"
        "_ = a @ a\n"
        "first = get()\n"
        "pc.set_num_threads(2)\n"
        "_ = a @ a\n"
        "print(first, get(), pc.get_num_threads())\n"
    )
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONPATH": str(Path(pc.__file__).parent.parent)}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True
    ).stdout.split()
    assert out == ["1", "2", "2"]


def test_6_2_blas_thread_count_is_set_once():
    """A float64 GEMM raised OpenBLAS's process-wide thread count around each
    call and LAPACK defaulted to 8 threads; with the GIL released, another Python thread could be
    inside OpenBLAS while the count changed, which OpenBLAS does not support. The count is the
    budget now, for every call (capped at the physical cores), and
    only set_num_threads changes it."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import ctypes, threading, numpy as np, pycauset as pc\n"
        "get = ctypes.CDLL(pc._native._blas_info()['path']).scipy_openblas_get_num_threads64_\n"
        "seen = set()\n"
        "x = np.random.default_rng(0).random((400, 400))\n"
        "a, f = pc.matrix(x), pc.matrix(x.astype(np.float32))\n"
        "def work():\n"
        "    for _ in range(5):\n"
        "        a @ a; pc.inv(a); f @ f\n"
        "        seen.add(get())\n"
        "ts = [threading.Thread(target=work) for _ in range(4)]\n"
        "[t.start() for t in ts]\n"
        "while any(t.is_alive() for t in ts): seen.add(get())\n"
        "want = pc._native._blas_threads()\n"
        "print(sorted(seen) == [want], get() == want)\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    env["PYTHONPATH"] = str(Path(pc.__file__).parent.parent)
    out = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
    assert out.stdout.split() == ["True", "True"], out.stdout + out.stderr


def test_6_2_no_openmp_runtime():
    """OpenMP was a fourth thread pool (through Eigen's internal parallelism;
    our code has no `omp parallel`), outside the thread budget. The engine links no OpenMP runtime
    and Eigen runs single-threaded; `omp simd` loops vectorise through -fopenmp-simd."""
    import subprocess
    import sys
    from pathlib import Path

    if not sys.platform.startswith("linux"):
        pytest.skip("reads /proc/self/maps")
    code = (
        "import numpy as np, pycauset as pc\n"
        "a = pc.symmetric(np.eye(50) + 0.01)\n"
        "pc.eigvals_arnoldi(a, 3, 10); pc.eigvalsh(a); a + a; pc.sum(a)\n"
        "print(any('libgomp' in l or 'libomp' in l for l in open('/proc/self/maps')))\n"
    )
    import os

    env = {**os.environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent)}
    out = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
    assert out.stdout.split() == ["False"], out.stdout + out.stderr


def test_3_4_C11_dot_and_norm_do_not_depend_on_the_thread_count():
    """Review 3.4 C-11: BLAS ddot split a block across its own threads, so dot and norm changed
    in the last digits with the thread count."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys, numpy as np, pycauset as pc\n"
        "pc.set_num_threads(int(sys.argv[1]))\n"
        "r = np.random.default_rng(0)\n"
        "x = r.standard_normal(1_000_003) * 10.0 ** r.integers(-8, 8, 1_000_003)\n"
        "v = pc.vector(x)\n"
        "print(repr(pc.dot(v, v)), repr(pc.norm(v)), repr(pc.norm(pc.matrix(x[:1_000_000].reshape(1000, 1000)))))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent)}
    outs = [subprocess.run([sys.executable, "-c", code, str(t)], env=env, check=True, capture_output=True,
                           text=True).stdout for t in (1, 2, 3)]
    assert outs[0] == outs[1] == outs[2]


def test_3_7_C1_closed_objects_raise_instead_of_crashing():
    """Review 3.7 C-1: np.asarray / pc.to_numpy of a closed matrix or vector segfaulted."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import numpy as np, pycauset as pc\n"
        "cases = []\n"
        "for make in (lambda: pc.zeros((3, 3)), lambda: pc.zeros(3)):\n"
        "    window = lambda m: m[0:2, 0:2] if isinstance(m, pc.MatrixBase) else m[0]\n"
        "    for op in (np.asarray, pc.to_numpy, lambda m: m + 1, pc.sum, window):\n"
        "        m = make(); m.close()\n"
        "        try:\n            op(m); cases.append('no error')\n"
        "        except ValueError as e:\n"
        "            cases.append('ValueError' if 'closed' in str(e) else 'other ' + str(e))\n"
        "        except Exception as e:\n            cases.append(type(e).__name__ + ' ' + str(e))\n"
        "print(cases)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent)}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    out = eval(r.stdout.strip())
    assert all(c == "ValueError" for c in out), out


def test_3_7_C3_numpy_import_normalises_byte_order_and_strides():
    """Review 3.7 C-3: big-endian float16 imported byte-swapped; a struct field (9-byte stride)
    read the wrong memory; '>f8' and '>i4' raised."""
    base = np.arange(1.0, 7.0).reshape(2, 3)
    rec = np.zeros((2, 3), dtype=[("x", "<f8"), ("y", "u1")])
    rec["x"] = base
    field = rec["x"]
    assert field.strides[1] == 9
    I3 = pc.matrix(np.eye(3))
    for arr in (base.astype(">f2"), base.astype(">f8"), base.astype(">i4"), field):
        want = arr.astype(np.float64)
        np.testing.assert_array_equal(np.asarray(pc.asarray(arr)).astype(np.float64), want)
        np.testing.assert_array_equal(np.asarray(pc.matrix(arr)).astype(np.float64), want)
        np.testing.assert_allclose(np.asarray(pc.zeros((2, 3)) + arr).astype(np.float64), want)
        np.testing.assert_allclose(np.asarray(I3 @ arr.T).astype(np.float64), want.T)
    np.testing.assert_array_equal(np.asarray(pc.asarray(rec["x"][0])), base[0])


def test_3_7_C4_close_from_another_thread_during_export_or_save(tmp_path):
    """Review 3.7 C-4: the GIL-released export and payload write read storage another thread
    could free (segfault, or a write from freed memory)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import threading, numpy as np, pycauset as pc, sys\n"
        "bad = 0\n"
        "for trial in range(20):\n"
        "    A = pc.matrix(np.random.rand(300, 300)); V = A.T; del A\n"
        "    v = pc.vector(np.random.rand(400_000))\n"
        "    t = threading.Thread(target=lambda: (V.close(), v.close()))\n"
        "    t.start()\n"
        "    for obj, f in ((V, np.asarray), (v, lambda o: pc.save(o, sys.argv[1]))):\n"
        "        try:\n            f(obj)\n"
        "        except ValueError:\n            pass\n"
        "        except RuntimeError as e:\n            bad += 'closed' not in str(e)\n"
        "    t.join()\n"
        "print(bad)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(pc.__file__).parent.parent), "MALLOC_MMAP_THRESHOLD_": "131072"}
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "v.pycauset")], env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])


def test_3_8_C15_file_helpers_write_where_they_say(tmp_path):
    """Review 3.8 C-15: save_npy / save_npz returned a path NumPy had not written (it appended
    the suffix); convert_file ignored dtype for a .pycauset destination."""
    M = pc.matrix(np.arange(4.0).reshape(2, 2))
    for f in (pc.save_npy, pc.save_npz):
        p = f(M, tmp_path / ("nosuffix_" + f.__name__))
        assert p.exists() and p == tmp_path / ("nosuffix_" + f.__name__)
    np.testing.assert_array_equal(np.load(tmp_path / "nosuffix_save_npy"), np.arange(4.0).reshape(2, 2))
    pc.save_npy(M, tmp_path / "c.npy")
    with pytest.raises(TypeError, match="dtype"):
        pc.convert_file(tmp_path / "c.npy", tmp_path / "c.pycauset", dtype="float32")
    with pytest.raises(ValueError, match="source"):
        pc.convert_file(tmp_path / "c.bin", tmp_path / "c.npy")


def test_3_8_C19_pickle_round_trips_values_and_class():
    """Review 3.8 C-19: matrices could not be pickled (multiprocessing, joblib, deepcopy)."""
    import copy
    import pickle

    objs = [
        pc.matrix(np.arange(6.0).reshape(2, 3)),
        pc.matrix(np.arange(4, dtype=np.int8).reshape(2, 2)) * 3,
        pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1)),
        pc.TriangularMatrix(3, dtype="float64", has_diagonal=True),
        pc.symmetric(np.eye(3) + 1),
        pc.hermitian(np.array([[1, 1j], [-1j, 2]])),
        pc.diag([1.0, 2.0]),
        pc.IdentityMatrix(3) * 2.0,
        pc.IdentityMatrix(2, 3),
        pc.vector([1.0, 2.0]),
        pc.vector([1, 2]).T,
        pc.matrix(np.eye(2)).T,
    ]
    for o in objs:
        for c in (pickle.loads(pickle.dumps(o)), copy.deepcopy(o)):
            assert type(c) is type(o) and c.dtype == o.dtype and c.shape == o.shape, (type(o), type(c))
            np.testing.assert_array_equal(np.asarray(c), np.asarray(o))


def test_3_8_C19_causal_sets_pickle():
    import pickle

    c = _d2.sprinkle(30, seed=3)
    d = pickle.loads(pickle.dumps(c))
    np.testing.assert_array_equal(np.asarray(d.C), np.asarray(c.C))
    assert d.n == c.n and d.spacetime.dimension() == c.spacetime.dimension()


def test_3_7_C10_one_underpromotion_warning_for_every_operand_kind():
    """float64 M * np.float32(0.5), vector mixes and matvec gave a narrower dtype silently."""
    import itertools
    import operator as o

    widths = {"float16": 16, "float32": 32, "float64": 64, "complex64": 32, "complex128": 64}
    dts = ["float16", "float32", "float64", "complex64", "complex128"]
    for da, db in itertools.product(dts, dts):
        if da == db:
            continue
        A, B = pc.matrix(np.ones((2, 2), dtype=da)), pc.matrix(np.ones((2, 2), dtype=db))
        va, vb = pc.vector(np.ones(2, dtype=da)), pc.vector(np.ones(2, dtype=db))
        s = np.dtype(db).type(1)
        narrower_than_numpy = None
        for x, y, ops in (
            (A, B, (o.add, o.sub, o.mul, o.truediv, o.matmul)), (A, s, (o.add, o.sub, o.mul, o.truediv)),
            (s, A, (o.add, o.sub, o.mul, o.truediv)), (va, vb, (o.add, o.sub, o.mul, o.truediv)),
            (va, s, (o.add, o.mul)), (s, va, (o.sub, o.truediv)), (A, vb, (o.matmul,)),
        ):
            for op in ops:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    r = op(x, y)
                narrower_than_numpy = widths[str(r.dtype)] < widths[np.result_type(da, db).name]
                count = sum(issubclass(m.category, pc.PyCausetDTypeWarning) for m in w)
                assert count == (1 if narrower_than_numpy else 0), (type(x).__name__, op.__name__, da, db, r.dtype)


def test_3_7_C16_first_use_of_native_lookups_from_threads():
    """The native code's cached Python objects were function-local statics initialised under the
    C++ guard: two threads using them first could deadlock. Run the first uses from threads in a
    fresh interpreter."""
    import subprocess
    import sys

    code = (
        "import threading, numpy as np, pycauset as pc\n"
        "A = pc.matrix(np.zeros((2, 2)))\n"
        "def work():\n"
        "    for _ in range(200):\n"
        "        pc.DenseMatrix(2, dtype=np.float32); A + np.float32(1); A[0, 0] = 2.0\n"
        "ts = [threading.Thread(target=work) for _ in range(8)]\n"
        "[t.start() for t in ts]; [t.join(30) for t in ts]\n"
        "assert not any(t.is_alive() for t in ts)\n"
        "print('ok')\n"
    )
    import os

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.stdout.strip() == "ok", out.stderr


def test_3_8_C20_C21_debug_lines_errors_and_warnings(capsys):
    """debug_mode lines had no dtype (a missing accessor), vectors no shape, pc.matmul logged
    twice; pc.foo named the private module; causal_matrix warned UserWarning at the factory."""

    A, v = pc.matrix(np.eye(2)), pc.vector([1.0, 2.0])
    pc.debug_mode = True
    try:
        pc.matmul(A, v)
    finally:
        pc.debug_mode = False
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("[pycauset] matmul D")]
    assert lines == ["[pycauset] matmul DenseMatrix 2x2 float64 RAM @ DenseVector 2 float64 RAM"]
    with pytest.raises(AttributeError, match="module 'pycauset' has no attribute 'foo'"):
        pc.foo
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        pc.causal_matrix(np.array([[0, 2], [1, 0]]))
    assert {m.category for m in w} == {pc.PyCausetDTypeWarning, pc.PyCausetWarning}
    assert all(m.filename == __file__ for m in w)


def test_3_9_C3_saved_derived_values_are_checked_against_the_payload(tmp_path):
    """A payload edited outside PyCauset (np.memmap r+) served the determinant saved with it."""

    a = np.random.default_rng(0).random((6, 6))
    A = pc.matrix(a)
    pc.det(A)
    p = tmp_path / "x.pycauset"
    pc.save(A, p)
    hits = pc._native._derived_cache_stats()[0]
    assert pc.det(pc.load(p)) == pytest.approx(np.linalg.det(a))
    assert pc._native._derived_cache_stats()[0] == hits + 1  # unchanged: the saved value is used
    mm = np.memmap(p, dtype=np.float64, mode="r+", offset=4096, shape=(6, 6))
    mm[0, 0] = 1000.0
    mm.flush()
    del mm
    with pytest.raises(ValueError, match="does not match its checksum"):  # verified when asked
        pc.load(p, verify=True)
    with warnings.catch_warnings():  # the default: unverified, and load reads none of the payload
        warnings.simplefilter("error")
        B = pc.load(p)
    a[0, 0] = 1000.0
    hits = pc._native._derived_cache_stats()[0]
    with pytest.warns(pc.PyCausetStorageWarning, match="payload changed"):  # but its saved derived
        assert pc.det(B) == pytest.approx(np.linalg.det(a))  # values are checked at first use (dropped)
    assert pc._native._derived_cache_stats()[0] == hits
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pc.det(B) == pytest.approx(np.linalg.det(a))  # (the recomputed value, once)


def test_E6e_a_loaded_file_saved_again_keeps_only_checked_values(tmp_path):
    """Load no longer checks saved derived values (their first use does): a save before that use
    must not carry them over unchecked, under the new file's checksum."""
    a = np.random.default_rng(1).random((6, 6))
    A = pc.matrix(a)
    pc.det(A)
    p, q = tmp_path / "x.pycauset", tmp_path / "y.pycauset"
    pc.save(A, p)
    mm = np.memmap(p, dtype=np.float64, mode="r+", offset=4096, shape=(6, 6))
    mm[0, 0] = 1000.0
    mm.flush()
    del mm
    B = pc.load(p)
    with pytest.warns(pc.PyCausetStorageWarning, match="payload changed"):
        pc.save(B, q)
    a[0, 0] = 1000.0
    hits = pc._native._derived_cache_stats()[0]
    assert pc.det(pc.load(q)) == pytest.approx(np.linalg.det(a))
    assert pc._native._derived_cache_stats()[0] == hits  # recomputed: nothing stale was saved


def test_3_4_C5_kernels_release_the_gil_and_threads_agree():
    """Kernels held the GIL: a long matmul froze every other Python thread. Matmul, matvec and
    the LAPACK entries release it (operands pinned); concurrent calls on shared inputs give the
    serial results."""
    import threading

    rng = np.random.default_rng(0)
    a = rng.random((120, 120)) + 120 * np.eye(120)
    A = pc.matrix(a)
    v = pc.vector(rng.random(120))
    jobs = {
        "matmul": lambda: np.asarray(A @ A),
        "matvec": lambda: np.asarray(A @ v),
        "inv": lambda: np.asarray(pc.inv(A)),
        "solve": lambda: np.asarray(pc.solve(A, v)),
        "det": lambda: pc.slogdet(A)[1],
        "eigvalsh": lambda: np.asarray(pc.eigvalsh(A + A.T)),
        "svd": lambda: np.asarray(pc.svd(A)[1]),
        "qr": lambda: np.asarray(pc.qr(A)[1]),
        "cholesky": lambda: np.asarray(pc.cholesky(A @ A.T)),
    }
    serial = {k: f() for k, f in jobs.items()}
    results: dict = {}
    errors: list = []

    def run(k):
        try:
            for _ in range(5):
                results.setdefault(k, []).append(jobs[k]())
        except Exception as e:  # pragma: no cover - reported below
            errors.append((k, e))

    threads = [threading.Thread(target=run, args=(k,)) for k in jobs for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors and not any(t.is_alive() for t in threads)
    for k, outs in results.items():
        for r in outs:
            np.testing.assert_allclose(r, serial[k], rtol=1e-10, atol=1e-10, err_msg=k)

    # Another Python thread runs while a long product computes. `B @ B` is lazy (L3): it is
    # computed by the element read, which holds the GIL, so the engine's runner releases it.
    B = pc.matrix(rng.random((1500, 1500)))
    done, ticks = threading.Event(), [0]
    t = threading.Thread(target=lambda: ((B @ B)[0, 0], done.set()))
    t.start()
    while not done.is_set():
        ticks[0] += 1
    t.join()
    assert ticks[0] > 1000


def test_3_7_C6_export_guard_is_memory_error_and_complex_none_is_nan_nan():
    """Review 3.7 C-6 leftovers: the export size guard raised RuntimeError (NumPy's class for an
    array it cannot allocate is MemoryError), and None into a complex element gave nan + 0j
    (NumPy: nan + nan j)."""
    m = pc.matrix(np.ones((10, 10)))
    pc.set_export_max_bytes(100)
    try:
        for export in (lambda: pc.to_numpy(m), lambda: np.asarray(m), lambda: m._to_numpy_fast()):
            with pytest.raises(MemoryError, match="ceiling"):
                export()
    finally:
        pc.set_export_max_bytes(None)  # the default
    z = pc.matrix(np.ones((2, 2)), dtype="complex128")
    z[0, 0] = None
    a = np.ones((2, 2), dtype=np.complex128)
    a[0, 0] = None
    assert np.isnan(complex(z[0, 0]).real) and np.isnan(complex(z[0, 0]).imag)
    assert np.isnan(a[0, 0].real) and np.isnan(a[0, 0].imag)


def test_value_bounds_are_saved_with_the_file(tmp_path):
    m = pc.matrix(np.array([[1, 2], [3, 2**40]], dtype=np.int64))
    assert m.value_bounds == (1, 2**40)
    pc.save(m, tmp_path / "m.pycauset")
    hits = pc._native._derived_cache_stats()[0]
    r = pc.load(tmp_path / "m.pycauset")
    assert r.value_bounds == (1, 2**40)
    assert pc._native._derived_cache_stats()[0] == hits + 1  # from the file, no scan


def test_phase_4_2_init_is_a_facade():
    # The public functions live in _internal/api/; __init__.py only
    # sets the environment, re-exports and builds __all__ (it was 1,600 lines of definitions).
    import ast
    import inspect
    from pathlib import Path

    src = Path(pc.__file__).read_text()
    defs = [n.name for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    # (A Windows wheel's __init__.py also holds delvewheel's DLL-directory patch.)
    assert [d for d in defs if not d.startswith("_delvewheel_patch")] == ["__getattr__", "__dir__"]
    assert len(src.splitlines()) < 420  # (the re-exports, one name a line, grow with the public API)
    for name in ("matrix", "matmul", "save", "set_backing_dir", "diag", "plot_hasse"):
        assert inspect.getmodule(getattr(pc, name)).__name__.startswith("pycauset._internal.api.")


def test_memory_pool_reuses_freed_storage_and_clears_when_asked():
    # Maintainer decision: freed RAM storage blocks (>= 128 KiB) are kept for reuse,
    # up to a configurable limit; a reused block is cleared wherever zeroed storage is asked for.
    import gc

    before = pc.set_memory_pool(64 * 1024**2)
    try:
        n = 300  # 720 KB of float64
        a = pc.matrix(np.full((n, n), 7.0))
        b = a + 1.0
        del a, b
        gc.collect()
        assert pc.get_memory_pool()["held"] > 0
        z = pc.zeros((n, n))  # zeroed storage: a reused block of 7s is cleared
        assert float(np.abs(np.asarray(z)).max()) == 0.0
        t = pc.TriangularMatrix(n, dtype="float64", has_diagonal=True)
        assert float(np.abs(np.asarray(t)).max()) == 0.0
        x = pc.matrix(np.arange(n * n, dtype=np.float64).reshape(n, n))
        for _ in range(3):  # results through reused blocks: the values are the computed ones
            np.testing.assert_array_equal(np.asarray(x * 2.0 + 1.0), np.arange(n * n).reshape(n, n) * 2.0 + 1.0)
        assert pc.set_memory_pool(0) == 64 * 1024**2  # off: frees what it holds
        assert pc.get_memory_pool() == {"limit": 0, "held": 0}
        del x, z, t
        gc.collect()
        assert pc.get_memory_pool()["held"] == 0
        with pytest.raises(ValueError):
            pc.set_memory_pool(-1)
        with pytest.raises(TypeError):
            pc.set_memory_pool(1.5)
    finally:
        pc.set_memory_pool(before)
    assert pc.set_memory_pool(None) == before  # None: the default
    assert pc.get_memory_pool()["limit"] == 256 * 1024**2


@pytest.mark.skipif(not hasattr(native, "_resident_bytes"), reason="needs the write-behind diagnostics")
def test_opened_file_pages_are_released_and_values_kept(tmp_path):
    # Pages read through the mapping of an opened file stayed in the process until it exited
    # (two scans of an opened 62.5 GB causal matrix took the available memory to 0.1 GB): the
    # write-behind passes now release them, except the resident part. The values, and writes to
    # the opened (copy-on-write) matrix, are unchanged by a release.
    import sys

    psutil = pytest.importorskip("psutil")
    n = 2896  # 64 MB of float64
    a = np.random.default_rng(5).standard_normal((n, n))
    pc.save(pc.matrix(a), tmp_path / "m.pycauset")
    m = pc.load(tmp_path / "m.pycauset")
    try:
        np.testing.assert_array_equal(to_np(m), a)  # every page read
        # A small file fits in the resident part whole: a pass keeps it (Windows; elsewhere the
        # page cache decides, and no mapping has a resident part).
        if sys.platform == "win32":
            assert native._resident_bytes() > 0 or native._get_ram_safety_margin() > 2**40
        else:
            assert native._resident_bytes() == 0
        before = psutil.Process().memory_info().rss
        # No resident part: switched off, it is let go at once (catalog 855), and the pass releases
        # every other page.
        native._set_io_hints(True, True, False)
        # (Windows: the first write maps the copy-on-write view in the read-only one's place and
        # trims the pages read through that one then: one registration per file, catalog 616.)
        m[3, 4] = 7.5
        native._write_behind_flush_now()
        after = psutil.Process().memory_info().rss
        if sys.platform == "win32":
            assert before - after > 48 * 2**20
        a[3, 4] = 7.5
        np.testing.assert_array_equal(to_np(m), a)
    finally:
        native._set_io_hints(True, True, True)


def test_tile_buffers_come_from_the_memory_pool():
    # A kernel that reads a structured operand a tile of rows at a time took each tile's buffer
    # from the C library's heap. On Windows that heap gives back the pages of a freed block of
    # 128 KiB or more, so every tile faulted its pages in again: the same comparison of two
    # 1024 x 1024 triangles took 0.2 to 1 ms. The buffers come from the memory pool, which keeps
    # them: after one comparison it holds at least one tile's buffer (the transposed operand's;
    # the symmetric one is read from its stored rows).
    n = 1024
    a = np.random.default_rng(41).standard_normal((n, n))
    s, d = pc.symmetric(a + a.T), pc.matrix(a)
    before = pc.set_memory_pool(0)  # empties the pool
    try:
        pc.set_memory_pool(256 * 2**20)
        got = to_np(s == d.T)  # float64 tiles of 32 rows: 256 KiB each
        assert pc.get_memory_pool()["held"] >= 256 * 2**10
        np.testing.assert_array_equal(got, (a + a.T) == a.T)
    finally:
        pc.set_memory_pool(before)


def test_memory_pool_keeps_at_most_the_room():
    # Bug 690: the pool kept up to its 256 MiB limit whatever the memory budget, and held 225 MB
    # of a 300 MB set_memory_limit (every new object then went to a file); in a 500 MB cgroup it
    # kept 129-171 MB and the next product was killed by the kernel. Above a 128 MiB floor (the
    # I/O stripes and tile buffers of passes past the memory) it keeps at most the room, which
    # already counts what it holds; the floor only out of what the machine can still give.
    # 20 freed 8 MiB results: under a limit with no room, with no room on the machine, with room.
    import gc

    def free_twenty():
        request = native._set_thread_placement(-2)  # in RAM whatever the room
        try:
            a = pc.zeros((1024, 1024))
            rs = [pc.materialize(a + float(k)) for k in range(20)]
        finally:
            native._set_thread_placement(request)
        del rs
        gc.collect()
        held = pc.get_memory_pool()["held"]
        pc.set_memory_pool(0)  # emptied for the next case
        pc.set_memory_pool(256 * 2**20)
        return held

    before = pc.set_memory_pool(0)
    limit = pc.get_memory_limit()
    try:
        pc.set_memory_pool(256 * 2**20)
        pc.set_memory_limit(1)  # the user's cap: no room, the machine's memory free
        try:
            held = free_twenty()
        finally:
            pc.set_memory_limit(limit)
        assert 0 < held <= 128 * 2**20
        with pinned_room(1):  # the machine (a cgroup) has none: nothing kept
            assert free_twenty() == 0
        assert free_twenty() >= 20 * 8 * 2**20  # room: every one kept
    finally:
        pc.set_memory_limit(limit)
        pc.set_memory_pool(before)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc's heaps")
def test_freed_ram_storage_goes_back_to_the_system():
    # Bug 690: RAM storage came from the C library, and glibc kept freed blocks in its heaps once
    # its mmap threshold had grown (to the largest block freed): an hour's session held 280 MB of
    # freed memory against 10 MB live. The storage is the system's pages, unmapped when freed.
    # In a child whose resident memory is PyCauset's own (_own_memory.py: under ASan the
    # sanitizer's quarantine and fake stacks grew it 5-23 MB here).
    import subprocess

    pytest.importorskip("psutil")
    code = r"""
import gc
import psutil, pycauset as pc
pc.set_memory_pool(0)  # nothing kept by the pool
big = pc.materialize(pc.zeros((2000, 2000)) + 1.0)  # 32 MB: raised glibc's threshold
a = pc.zeros((1600, 1600))
del big
gc.collect()
rss = psutil.Process().memory_info().rss
for k in range(3):  # 20 MB results, under the raised threshold
    r = pc.materialize(a + float(k))
    del r
    gc.collect()
print(psutil.Process().memory_info().rss - rss)
"""
    out = subprocess.run([sys.executable, "-c", code], env=own_memory_env(), check=True, capture_output=True,
                         text=True, timeout=300)
    assert int(out.stdout.split()[-1]) < 4 * 2**20


@pytest.mark.parametrize("threads", [9, 12, 20])
def test_a_large_copy_on_several_threads_keeps_its_last_bytes(threads):
    # The threaded memcpy cut `bytes` into one slice a worker, each bytes / workers rounded up
    # to a cache line. When that quotient was already a multiple of 64 and the division had a
    # remainder, the last `bytes % workers` bytes were never copied: the last element of an
    # imported or copied matrix was 0 (1547 x 1547 float64 on 9 or more threads). Sizes chosen
    # so that it happens for this thread count.
    before = pc.get_num_threads()
    pc.set_num_threads(threads)
    try:
        per_worker = (2 << 20) + 64 * 5                # a multiple of 64, at least 2 MiB
        for dtype, extra in (("float64", 8), ("int64", 8), ("complex128", 16 if threads > 16 else 8)):
            item = np.dtype(dtype).itemsize
            if extra % item:
                continue
            n = (threads * per_worker + extra) // item
            a = np.arange(1, n + 1).astype(dtype)
            v = pc.vector(a)
            assert to_np(v)[-1] == a[-1] and np.array_equal(to_np(v), a)
            assert np.array_equal(to_np(v.copy()), a)
            m = pc.matrix(a.reshape(1, n))
            assert np.array_equal(to_np(m), a.reshape(1, n))
            assert np.array_equal(to_np(m.copy()), a.reshape(1, n))
    finally:
        pc.set_num_threads(before)


def test_a_sprinkle_too_large_for_memory_says_how_large(monkeypatch):
    # density=1e12 (n ~ 5e11) raised MemoryError "bad allocation" with no size. The engine's
    # refusal is simulated (a real one allocates terabytes).
    import sys

    native = sys.modules["pycauset.causet"]._native

    def refuse(*args):
        raise MemoryError("bad allocation")

    monkeypatch.setattr(native, "_sprinkle_points", refuse)
    with pytest.raises(MemoryError, match=r"sprinkling 1000000 elements needs .* bytes"):
        _d2.sprinkle(10**6, seed=1)


def test_a_backing_file_the_disk_cannot_hold_says_so():
    # A backing file the disk cannot hold (a causal set of n = 10**7 needs 6 TB) raised
    # RuntimeError "Failed to set end of file", with no file, size or reason. 800 TB of float64
    # zeros exceeds any disk, so the check does not depend on the machine's free space. Since
    # catalog 99 the space is reserved on every system and no room is MemoryError. The call's plan
    # refuses it, naming the operation, the directory and its free space, before a file is made.
    refusal = r"^zeros would write about 8\d{14} bytes of files .* backing directory \S+, and its disk has \d+ bytes"
    with pytest.raises(MemoryError, match=refusal):
        pc.zeros((10**7, 10**7))


def test_set_num_threads_takes_a_count_of_threads():
    # set_num_threads(0) set 1 silently, -2 printed the binding's "incompatible function
    # arguments", 2.0 likewise, and 2**40 was accepted (every loop then ran on one thread, and
    # OpenBLAS's int count wrapped).
    before = pc.get_num_threads()
    try:
        for bad in (0, -2, 2**40):
            with pytest.raises(ValueError, match="between 1 and"):
                pc.set_num_threads(bad)
        for bad in (2.5, "4", True):  # (2.0 is a count: whole-number floats are)
            with pytest.raises(TypeError, match="integer"):
                pc.set_num_threads(bad)
        assert pc.get_num_threads() == before
        import os

        with pytest.warns(pc.PyCausetPerformanceWarning, match="hardware threads"):
            pc.set_num_threads((os.cpu_count() or 1) + 1)
        pc.set_num_threads(np.int64(1))
        assert pc.get_num_threads() == 1
    finally:
        pc.set_num_threads(before)


def test_load_checks_the_payload_against_its_checksum(tmp_path):
    # One flipped bit of a .pycauset payload loaded without error as another matrix (a causal
    # set: another, usually not transitive, order); only the header and metadata had CRCs.
    # save writes a checksum of the payload, load checks it; verify=False opens it unchecked.
    from pycauset._internal import container

    c = pc.causet(_d2.sprinkle(200, seed=4).C.copy())  # (a set of stored bits: a sprinkle stores points)
    p = tmp_path / "c.pycauset"
    c.save(p)
    ref = to_np(c.C)
    offset = container._read_active_slot_and_typed_metadata(p)[0]["payload_offset"]
    raw = bytearray(p.read_bytes())
    raw[offset + 5] ^= 0x10  # row 0's sixth byte: one relation of element 0
    p.write_bytes(bytes(raw))
    for load in (pc.load, pc.CausalSet.load):  # verify=True (off by default: the maintainer, 2026-12-11)
        with pytest.raises(ValueError, match="does not match its checksum"):
            load(p, verify=True)
    bad = pc.CausalSet.load(p)
    assert (to_np(bad.C) != ref).sum() == 1
    for obj in (pc.matrix(np.arange(12.0).reshape(3, 4)), pc.vector([1, 2, 3]), pc.IdentityMatrix(3),
                pc.TriangularMatrix(5, dtype="int16"), pc.matrix(np.ones((3, 3)) * (1 + 1j)).T):
        q = tmp_path / "m.pycauset"
        pc.save(obj, q)
        np.testing.assert_array_equal(to_np(pc.load(q)), to_np(obj))


def test_a_causal_set_is_not_exported_as_a_pickled_object(tmp_path):
    # pc.to_numpy(c), pc.save_npy(c, path), pc.save_npz and convert_file of a causal-set file to
    # .npy gave (or wrote) NumPy's 0-d object array, the pickled CausalSet, which np.load
    # refuses. They raise; np.asarray(c) stays NumPy's object array, as for any Python object,
    # so causal sets still fit in object arrays.
    c = _d2.sprinkle(20, seed=1)
    exports = (pc.to_numpy, lambda x: pc.save_npy(x, tmp_path / "c.npy"),
               lambda x: pc.save_npz(x, tmp_path / "c.npz"))
    for export in exports:
        with pytest.raises(TypeError, match=r"c\.C"):
            export(c)
    p = tmp_path / "c.pycauset"
    c.save(p)
    with pytest.raises(TypeError, match="holds a CausalSet"):
        pc.convert_file(p, tmp_path / "c2.npy")
    assert not any((tmp_path / f).exists() for f in ("c.npy", "c.npz", "c2.npy"))
    pc.convert_file(p, tmp_path / "c3.pycauset")  # .pycauset to .pycauset still copies it
    assert isinstance(pc.load(tmp_path / "c3.pycauset"), pc.CausalSet)
    ensemble = np.array([c, _d2.sprinkle(5, seed=2)], dtype=object)
    assert ensemble.shape == (2,) and ensemble[0] is c
    pc.save_npy(c.C, tmp_path / "C.npy")
    np.testing.assert_array_equal(np.load(tmp_path / "C.npy"), to_np(c.C))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork")
def test_a_forked_child_that_exits_leaves_the_parents_backing_files(tmp_path):
    # The child's exit destroyed its copies of the parent's objects, which deleted
    # the parent's live temporary files. (Since catalog 247 the name leaves the directory once
    # the file is mapped: the parent's storage stays live and readable after the child's exit.)
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent("""
        import os, sys, numpy as np, pycauset as pc
        pc._native._set_thread_placement(1)
        D = pc.matrix(np.ones((2, 2))); f = D.backing_file
        pid = os.fork()
        if pid == 0:
            sys.exit(0)
        os.waitpid(pid, 0)
        assert f in pc._native._live_temp_files(), f
        assert np.array_equal(np.asarray(D), np.ones((2, 2)))
        del D
        assert f not in pc._native._live_temp_files() and not os.path.exists(f), f
        print("ok")
    """)
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(pc.__file__)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env,
                         cwd=tmp_path)  # the backing files go to ./.pycauset
    assert out.stdout.strip() == "ok", out.stderr


def test_save_npy_refuses_a_non_path_before_writing(tmp_path):
    # open(True) is file descriptor 1: the bytes went to stdout, which was closed.
    M = pc.matrix(np.eye(2))
    for bad in (True, False, 1, 2.5, None):
        with pytest.raises(TypeError):
            pc.save_npy(M, bad)
        with pytest.raises(TypeError):
            pc.save_npz(M, bad)
    os.fstat(1)
    os.fstat(0)


def test_complex_sum_along_an_axis_adds_and_does_not_depend_on_threads():
    # It was ones @ a: (inf + 0i) * (1 + 0i) is inf + nan i, so a column holding inf summed to
    # nan + nan i (NumPy's a.sum(axis) adds: inf + 0i); its last bits followed the thread count
    #.
    a = np.array([[np.inf + 0j, 1 + 1j], [2 + 0j, 3 - 1j]])
    for dt in (np.complex128, np.complex64):
        M = pc.matrix(a.astype(dt))
        for ax in (0, 1):
            got = M.sum(axis=ax)
            assert got.dtype == ("complex128" if dt == np.complex128 else "complex64")
            assert np.array_equal(np.asarray(got), a.astype(dt).sum(axis=ax))
    rng = np.random.default_rng(67)
    b = rng.standard_normal((300, 257)) + 1j * rng.standard_normal((300, 257))
    B = pc.matrix(b)
    before = pc.get_num_threads()
    try:
        outs = []
        for t in (1, 2, 3, 4):
            pc.set_num_threads(t)
            outs.append([np.asarray(B.sum(axis=ax)) for ax in (0, 1)])
    finally:
        pc.set_num_threads(before)
    for o in outs[1:]:
        assert all(np.array_equal(o[k], outs[0][k]) for k in (0, 1))
    assert np.allclose(outs[0][0], b.sum(axis=0)) and np.allclose(outs[0][1], b.sum(axis=1))


def test_storage_past_the_backing_disk_raises_memory_error_at_once(tmp_path):
    # The backing file was sized sparse, so a file past the disk's free space died
    # with SIGBUS at the first write past it; causet(n=10**8) drew points for 68 s, then raised
    # RuntimeError. Both are MemoryError now, before any work, and the file is removed. (A
    # sprinkle's bits are built when read: 2 * 10**6 points, 250 GB of bits.)
    import math
    import shutil
    import time

    # Points enough that the bits (n^2 / 16 bytes) pass the disk's free space 1.5 times over: 2 *
    # 10**6 points (250 GB) fit a disk with 400 GB free, and the copy then wrote them (the PC).
    n = max(2 * 10**6, math.isqrt(int(1.5 * 16 * shutil.disk_usage(tmp_path).free)))
    big = _d2.sprinkle(n, seed=1)
    old_dir = pc._storage_root()
    pc.set_backing_dir(str(tmp_path))
    try:
        for make in (lambda: big.C.copy(), lambda: pc.ones((10**8, 10**8))):
            t = time.perf_counter()
            with pytest.raises(MemoryError, match="bytes"), warnings.catch_warnings():
                warnings.simplefilter("ignore", pc.PyCausetPerformanceWarning)  # the build's notice
                make()
            assert time.perf_counter() - t < 20
            assert not [p for p in os.listdir(tmp_path) if p.endswith(".pycauset-tmp")]
    finally:
        pc.set_backing_dir(old_dir)


def test_a_triangular_inverse_has_no_negative_zeros_on_any_thread_count():
    # ?trtri wrote -0.0 for unrelated pairs of inv(I - C), a different number on 1 and 2
    # threads (n = 200: 18,120 / 11,910); NumPy's inverse has 0.0.
    threads = pc.get_num_threads()
    c = pc.spacetime.MinkowskiDiamond(4).sprinkle(300, seed=204)
    try:
        results = []
        for th in (1, 2):
            pc.set_num_threads(th)
            Z = np.asarray(pc.inv(pc.identity(300) - c.C))
            assert not (np.signbit(Z) & (Z == 0)).any()
            results.append(Z)
        np.testing.assert_array_equal(results[0], results[1])
        Z = np.asarray(pc.inv(pc.identity(2) - pc.synthetic.antichain(2).C))
        assert not np.signbit(Z).any()
    finally:
        pc.set_num_threads(threads)


@pytest.mark.parametrize("make", [lambda: pc.symmetric(np.eye(3)), lambda: pc.hermitian(np.eye(3) + 0j),
                                  lambda: pc.antisymmetric(np.array([[0.0, 1.0], [-1.0, 0.0]]))])
def test_a_closed_symmetric_family_matrix_raises_instead_of_crashing(make):
    """Element reads, writes and str() of a closed Symmetric / Hermitian /
    AntiSymmetric matrix read freed storage (an access violation)."""
    s = make()
    s.close()
    for f in (lambda: s[0, 1], lambda: s.__setitem__((0, 1), 1), lambda: str(s), lambda: s.T[0, 1]):
        with pytest.raises(ValueError, match="closed"):
            f()


def test_tester_j_export_ignores_the_reserve_and_settings_take_any_byte_count():
    """Below the memory reserve, np.asarray of a 2 x 2 matrix raised "would not fit in
    free RAM" (the reserve was subtracted; it is for PyCauset's own objects). 162: an export
    ceiling from 2**63 was a raw pybind11 TypeError."""
    M = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    old = pc.get_memory_reserve()
    pc.set_memory_reserve(10**15)
    try:
        np.testing.assert_array_equal(np.asarray(M), [[1.0, 2.0], [3.0, 4.0]])
        assert M.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    finally:
        pc.set_memory_reserve(old)
    for ceiling in (2**63, 2**64 - 1):
        pc.set_export_max_bytes(ceiling)
        try:
            assert np.asarray(M).shape == (2, 2)
        finally:
            pc.set_export_max_bytes(None)


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_FSIZE is POSIX")
def test_save_that_cannot_write_raises_oserror_naming_the_file(tmp_path):
    """A save the disk refused raised RuntimeError "writing the payload failed"; NumPy
    raises OSError. A file-size limit stands in for a full disk."""
    import subprocess
    import textwrap
    target = tmp_path / "m.pycauset"
    code = textwrap.dedent(f"""
        import resource, signal
        import pycauset as pc
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, resource.RLIM_INFINITY))
        pc._native._set_thread_placement(-2)  # the operand in RAM whatever the room: its file met the limit first
        try:
            pc.save(pc.ones((1000, 1000)), {str(target)!r})
        except OSError as e:
            print("OSError", e.errno, e.filename)
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.stdout.split() == ["OSError", "27", str(target)], out.stderr
    assert list(tmp_path.iterdir()) == []


def test_a_small_object_stays_in_ram_below_the_reserve():
    """With the free RAM below the reserve, every new object went to a file, even a
    2 x 2 result or a row read (milliseconds each; a loop of row reads took seconds). Below 1 MiB
    an object stays in RAM; a larger one still goes to a file."""
    M = pc.matrix(np.ones((300, 300)))
    old = pc.get_memory_reserve()
    pc.set_memory_reserve(10**15)
    try:
        assert pc.vector([1.0, 2.0, 3.0]).backing_file == ":memory:"
        assert M[3].backing_file == ":memory:" and (M[0:2, 0:2] @ M[0:2, 0:2]).backing_file == ":memory:"
        assert pc.ones((400, 400)).backing_file.endswith(".pycauset-tmp")
    finally:
        pc.set_memory_reserve(old)


def test_pickle_and_copy_keep_a_scaled_integer_identitys_dtype():
    # The factor was pickled as a float; 3 * I of int32 came back a float64 diagonal.
    import copy
    import pickle
    for dt in ("int8", "int32", "int64", "uint16"):
        for V in (3 * pc.identity(2, dtype=dt), (pc.identity(2, dtype=dt).T * 3).conj()):
            for r in (pickle.loads(pickle.dumps(V)), copy.copy(V), copy.deepcopy(V)):
                assert type(r) is type(V) and r.dtype == V.dtype, dt
                assert np.array_equal(np.asarray(r), np.asarray(V))
    R = -pc.IdentityMatrix(2, 4, dtype="int32")
    assert pickle.loads(pickle.dumps(R)).dtype == "int32"


def test_load_during_a_save_of_the_same_path_gives_the_old_file_or_the_new(tmp_path):
    # Load opened the path for the header and again for the payload; a save renaming
    # another file over it in between made ~2% of loads fail (checksum mismatch, "File smaller
    # than expected", "no valid header slot"). Now the old file or the new one, never an error.
    import threading

    path = tmp_path / "m.pycauset"
    a = np.arange(64 * 64, dtype=np.float64).reshape(64, 64)
    versions = [pc.matrix(a), pc.matrix(-a[:32, :48])]
    pc.save(versions[0], path)
    stop = threading.Event()
    errors = []

    def saver():
        k = 0
        while not stop.is_set():
            k += 1
            try:
                pc.save(versions[k % 2], path)
            except Exception as e:  # noqa: BLE001 - reported below
                errors.append(e)
                return

    t = threading.Thread(target=saver)
    t.start()
    try:
        for _ in range(400):
            got = np.asarray(pc.load(path))
            assert any(got.shape == v.shape and np.array_equal(got, np.asarray(v)) for v in versions)
    finally:
        stop.set()
        t.join()
    assert not errors, errors


def test_save_and_load_path_and_verify_errors_are_numpys(tmp_path):
    # pc.save(A, "") raised OSError EBUSY (Path("") is "."), pc.load(directory)
    # "unsupported file format", load(verify="no") was accepted and verified.
    A = pc.matrix([[1.0, 2.0]])
    with pytest.raises(FileNotFoundError):
        pc.save(A, "")
    with pytest.raises(IsADirectoryError):
        pc.load(tmp_path)
    pc.save(A, tmp_path / "a.pycauset")
    for bad in ("no", 0, None):
        with pytest.raises(TypeError, match="verify"):
            pc.load(tmp_path / "a.pycauset", verify=bad)
    assert np.array_equal(np.asarray(pc.load(tmp_path / "a.pycauset", verify=np.False_)), [[1.0, 2.0]])


def test_dir_of_the_package_lists_no_imported_helpers():
    # dir(pc) listed `annotations` (the __future__ feature) and `os`.
    names = dir(pc)
    assert "annotations" not in names and "os" not in names
    assert "set_num_threads" in names and "matrix" in names


def test_a_killed_process_leaves_no_temporary_file(tmp_path):
    # A killed run left its *.pycauset-tmp files (40-60 GB) in the backing directory.
    # A temporary file is deleted at once (POSIX: unlinked once mapped; Windows: marked delete
    # pending at creation, the name listed until the last handle closes), so the space is freed
    # with the process however it ends (SIGKILL, TerminateProcess); the data stays readable
    # through the mapping.
    import subprocess

    code = (
        "import sys, numpy as np, pycauset as pc\n"
        f"pc.set_backing_dir({str(tmp_path)!r})\n"
        "pc._native._set_thread_placement(1)\n"
        "a = pc.matrix(np.arange(64.0 * 64).reshape(64, 64), storage='disk')\n"
        "b = a + a\n"
        "assert a.backing_file.endswith('.pycauset-tmp') and len(pc._native._live_temp_files()) == 2\n"
        "assert float(np.asarray(b)[63, 63]) == 2 * 4095.0\n"
        "print('ready', flush=True)\n"
        "sys.stdin.readline()\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env)
    try:
        line = p.stdout.readline()
        assert line.strip() == "ready", p.stderr.read()
        if sys.platform != "win32":
            assert not [f for f in os.listdir(tmp_path) if f.endswith(".pycauset-tmp")]
        p.kill()  # SIGKILL; TerminateProcess on Windows
        p.wait(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=60)
        for s in (p.stdin, p.stdout, p.stderr):
            s.close()
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".pycauset-tmp")]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork")
def test_a_fork_while_another_thread_is_in_blas_does_not_stall_that_thread():
    # OpenBLAS's fork handler stops its worker threads; a BLAS call in flight in
    # another thread (pc.solve, A @ A) then waited for them forever (NumPy's OpenBLAS does the
    # same). The engine's calls hold the fork until they are done.
    import subprocess

    code = _BLAS_IN_A_THREAD + (
        "for i in range(20):\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        os._exit(0)\n"
        "    os.waitpid(pid, 0)\n"
        "    time.sleep(0.01)\n"
        "stop = True\n"
        "for t in threads:\n"
        "    t.join()\n"
        "print('ok', flush=True)\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=120,
                         env=env)
    assert out.stdout.strip() == "ok", out.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends the other threads before unloading OpenBLAS")
@pytest.mark.skipif("libubsan" in os.environ.get("LD_PRELOAD", ""),
                    reason="UBSan flags pybind11's rethrow of the forced unwind that ends a daemon "
                           "thread at exit (a null exception object): a false positive; the plain Linux "
                           "job runs this test")
def test_the_interpreter_exits_while_daemon_threads_are_in_blas():
    # At exit OpenBLAS's destructor joined a worker thread still serving a daemon
    # thread's dgemm, and the process never ended (1 run in 3). The engine waits for its calls
    # in flight first, and holds new ones.
    import subprocess

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    for _ in range(8):
        out = subprocess.run([sys.executable, "-c", _BLAS_IN_A_THREAD + "print('exiting', flush=True)\n"],
                             capture_output=True, text=True, timeout=60, env=env)
        assert out.returncode == 0 and out.stdout.strip() == "exiting", out.stderr


def test_float_axis_sums_are_the_same_for_any_thread_count():
    # Real float sum(axis) / mean(axis) went to BLAS gemv (a product with ones), whose
    # last bits depended on the thread count (sum's docs promise the same result for any).
    rng = np.random.default_rng(5)
    saved = pc.get_num_threads()
    try:
        for dtype, n in (("float64", 700), ("float32", 1000), ("float16", 300), ("complex128", 300)):
            e = 2 if dtype == "float16" else 6
            a = rng.standard_normal((n, n)) * 10.0 ** rng.integers(-e, e, (n, n))
            if dtype == "complex128":
                a = a + 1j * rng.standard_normal((n, n))
            a = a.astype(dtype)
            M = pc.matrix(a)
            runs = {}
            for t in (1, 2, 4):
                pc.set_num_threads(t)
                runs[t] = [pc.to_numpy(M.sum(axis=ax)) for ax in (0, 1)] + [
                    pc.to_numpy(M.mean(axis=ax)) for ax in (0, 1)]
            for t in (2, 4):
                for got, want in zip(runs[t], runs[1]):
                    assert np.array_equal(got, want, equal_nan=True), (dtype, t)
            with np.errstate(all="ignore"):
                ref = a.astype(np.complex128 if dtype.startswith("complex") else np.float64)
                for ax in (0, 1):
                    tol = {"float64": 1e-12, "float32": 1e-5, "float16": 2e-3, "complex128": 1e-12}[dtype]
                    want = ref.sum(axis=ax)
                    got = runs[1][ax].astype(want.dtype)
                    scale = np.abs(ref).sum(axis=ax)
                    assert np.all(np.abs(got - want) <= tol * scale + 1e-300), (dtype, ax)
    finally:
        pc.set_num_threads(saved)
    # Zero signs as NumPy's (its sums start at +0.0: a column of -0.0 sums to +0.0), and the sum
    # of nothing.
    for z in (-np.zeros((3, 2)), np.zeros((3, 2))):
        for ax in (0, 1):
            got = pc.to_numpy(pc.matrix(z).sum(axis=ax))
            assert np.array_equal(np.signbit(got), np.signbit(z.sum(axis=ax)))
    for shape in ((0, 3), (3, 0)):
        e = pc.matrix(np.zeros(shape))
        for ax in (0, 1):
            got = pc.to_numpy(e.sum(axis=ax))
            assert got.shape == np.zeros(shape).sum(axis=ax).shape and not np.signbit(got).any()


def test_save_keeps_a_plain_view_and_saves_a_closure_view_or_slice_as_its_values(tmp_path):
    # The save / load pages said the view is saved; a slice of a transposed view is saved as
    # its values (class kept, factor 1, not transposed). The pages say so now; a plain view
    # (factor, transpose) is kept, and so is a closure view over a causal matrix's bits
    # ((C - C.T).T: its bits and the view, catalog 651; under PYCAUSET_LAZY=0 a plain view).
    C = pc.causal_matrix(6, seed=1)
    A = pc.matrix(np.arange(16.0).reshape(4, 4))
    p = tmp_path / "x.pycauset"
    closure = (C - C.T).T
    for M, kept in ((closure, True), (A.T[0:2, 0:2], False), (2 * A.T, True)):
        pc.save(M, p)
        L = pc.load(p)
        assert type(L) is type(M) and np.array_equal(pc.to_numpy(L), pc.to_numpy(M))
        assert (L.scalar == M.scalar and L.is_transposed() == M.is_transposed()) == kept
        p.unlink()


def test_dot_and_matmul_import_an_array_like_beside_a_vector():
    # pc.dot(list, v) and pc.dot(v, list) raised TypeError from `@` (np.dot takes
    # them); the public functions import array-likes (`_import_operand`).
    u = pc.vector([1.0, 2.0])
    assert pc.dot([1.0, 2.0], u) == 5.0 and pc.dot(u, [1.0, 2.0]) == 5.0
    r = pc.matmul([[1.0, 0.0], [0.0, 2.0]], u)
    assert np.array_equal(np.asarray(r), [1.0, 4.0])
    # Documented differences: a masked array is read as its data, an np.matrix as an array.
    m = np.ma.array([[1.0, 2.0]], mask=[[0, 1]])
    assert np.array_equal(pc.to_numpy(pc.matrix(m)), [[1.0, 2.0]])
    P = pc.matrix([[1.0, 2.0], [3.0, 4.0]])
    assert np.array_equal(pc.to_numpy(P * np.matrix([[1.0, 2.0], [3.0, 4.0]])), [[1.0, 4.0], [9.0, 16.0]])


def test_a_closed_matrix_or_vector_refuses_element_reads_at_its_structural_zeros():
    # After close() a triangle's empty part, a diagonal's off-diagonal and an
    # identity's elements still read 0 (they read no storage); a stored element raised.
    ms = [pc.TriangularMatrix(3, dtype="float64", has_diagonal=True), pc.diag(pc.vector([1.0, 2.0, 3.0])),
          pc.identity(3), pc.identity(3, dtype="int32"), pc.matrix(np.ones((3, 3)))]
    for m in ms:
        m.close()
        for read in (lambda: m[1, 0], lambda: m[0, 0]):
            with pytest.raises(ValueError, match="closed"):
                read()


def test_a_bool_matrix_pickles_as_bits():
    # A causal matrix (and a CausalSet) pickled its dense bool export, one byte an
    # element: 16x the saved file.
    import pickle
    c = _d2.sprinkle(800, seed=3)
    b = pickle.dumps(c.C)
    assert len(b) < 800 * 800 / 8 + 4096
    back = pickle.loads(b)
    assert type(back) is type(c.C) and np.array_equal(pc.to_numpy(back), pc.to_numpy(c.C))
    assert len(pickle.dumps(c)) < 800 * 800 / 8 + 800 * 2 * 8 + 8192  # its points, and the bits built above
    rng = np.random.default_rng(1)
    for x in (c.C.T, pc.matrix(rng.random((5, 7)) > 0.5), pc.vector(rng.random(9) > 0.5),
              pc.vector(rng.random(9) > 0.5).T, pc.matrix(np.zeros((0, 3), bool))):
        y = pickle.loads(pickle.dumps(x))
        assert y.shape == x.shape and str(y.dtype) == "bool"
        assert np.array_equal(pc.to_numpy(y), pc.to_numpy(x))


def test_openblas_never_gets_more_threads_than_physical_cores():
    # An explicit count went to OpenBLAS as given; past the physical cores its workers
    # oversubscribe the CPUs (qr n = 1500: 0.27 s on 4 threads of a 4-core VM, 3.2 s on 8; 5.6 s
    # on 19-20 threads of a 10-core / 20-thread CPU), so `set_num_threads(get_num_threads())` fell
    # off a cliff there. PyCauset's own pool still takes the count.
    before = pc.get_num_threads()
    cores = pc._native._physical_cores()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pc.set_num_threads(4 * cores)
        assert pc.get_num_threads() == 4 * cores
        assert pc._native._blas_threads() == cores
        pc.set_num_threads(1)
        assert pc._native._blas_threads() == 1
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pc.set_num_threads(before)


def test_the_payload_checksum_covers_every_byte(tmp_path):
    # R1 9(c): a checksum ignoring the fourth 8-byte lane of each 32-byte block passed the suite
    # (its test flipped one byte). A flipped bit anywhere in a payload fails the load: blocks of
    # 32, the 8-byte tail and the single bytes after it.
    from pycauset._internal import container

    for obj in (pc.matrix(np.arange(16.0).reshape(4, 4)), pc.vector(np.arange(45, dtype=np.int8))):
        p = tmp_path / "m.pycauset"
        pc.save(obj, p)
        slot = container._read_active_slot_and_typed_metadata(p)[0]
        good = p.read_bytes()
        for k in range(slot["payload_length"]):
            raw = bytearray(good)
            raw[slot["payload_offset"] + k] ^= 0x01
            p.write_bytes(bytes(raw))
            with pytest.raises(ValueError, match="does not match its checksum"):
                pc.load(p, verify=True)


def test_a_percolation_set_keeps_its_seed_through_save_and_load(tmp_path):
    # The seed was None after load (the order identical).
    c = pc.synthetic.transitive_percolation(0.3, 40, seed=12345)
    c.save(tmp_path / "c.pycauset")
    d = pc.CausalSet.load(tmp_path / "c.pycauset")
    assert d.seed == 12345
    assert np.array_equal(np.asarray(d.causal_matrix), np.asarray(c.causal_matrix))
    e = pc.synthetic.chain(5)
    e.save(tmp_path / "e.pycauset")
    assert pc.CausalSet.load(tmp_path / "e.pycauset").seed is None


def test_a_backing_file_larger_than_the_disk_is_refused_before_any_block_is_reserved():
    # The disk was reserved in full before the call failed, so other writers
    # saw a full disk and the error counted 0 bytes free. The free space it names is the
    # disk's, measured before anything was reserved.
    def free_bytes(path):
        import shutil

        return shutil.disk_usage(path).free

    # A first refusal names the backing directory; the second asks for 1.5x its free space.
    with pytest.raises(MemoryError) as e:
        pc.zeros((1 << 26, 1 << 26))  # 32 PB
    where = re.search(r"backing directory (.+), and its disk", str(e.value)).group(1)
    n = int(((free_bytes(where) * 1.5) / 8) ** 0.5) + 1
    with pytest.raises(MemoryError) as e:
        pc.zeros((n, n))
    named = re.search(r"(\d+) bytes free", str(e.value))
    assert named, str(e.value)
    assert int(named.group(1)) >= 0.5 * free_bytes(where), str(e.value)


def test_a_backing_file_leaves_the_disk_reserve_free():
    # A file that fits the free space but would leave less than the disk reserve (5% of the
    # disk, at most 10 GiB) is refused before any block is reserved: a full system disk stops
    # the whole machine (the page file cannot grow).
    import shutil

    with pytest.raises(MemoryError) as e:
        pc.zeros((1 << 26, 1 << 26))  # 32 PB: names the backing directory
    where = re.search(r"backing directory (.+), and its disk", str(e.value)).group(1)
    usage = shutil.disk_usage(where)
    reserve = min(usage.total // 20, 10 << 30)
    if reserve < 256 << 20 or usage.free < 2 * reserve:
        pytest.skip("the disk is too small or too full for this check")
    n = int(((usage.free - reserve // 2) / 8) ** 0.5)  # inside the free space, inside the reserve
    before = shutil.disk_usage(where).free
    with pytest.raises(MemoryError, match="kept free for the system"):
        pc.zeros((n, n), storage="disk")
    assert shutil.disk_usage(where).free > before - (1 << 30)


def test_a_save_leaves_the_disk_reserve_free(tmp_path):
    # pc.save, save_npy and save_npz check the disk reserve before their first byte (the same
    # check as a new backing file's): a save wrote until the disk was full.
    import shutil

    from pycauset._internal import persistence

    with open(tmp_path / "x.bin", "wb") as f:
        handle = persistence._os_handle(f.fileno())
        free = shutil.disk_usage(tmp_path).free
        with pytest.raises(MemoryError, match="kept free for the system"):
            native._require_disk_room(handle, free, "save")
        native._require_disk_room(handle, 1, "save")


def test_a_write_to_a_loaded_file_costs_what_it_writes(tmp_path):
    # A loaded file's write goes to its copy-on-write pages while the pages it writes fit the
    # memory budget (catalog 559: one element written into a file past the memory copied all of
    # it). Past it the storage is copied into a file of its own first (its written pages are
    # memory nothing releases). Windows' first write also needs commit room for the whole view.
    path = tmp_path / "m.pycauset"
    ref = np.arange(2048 * 2048, dtype=np.float64).reshape(2048, 2048)  # 32 MiB
    pc.save(pc.matrix(ref), path)
    M = pc.load(path)
    with pinned_room(4 << 20):  # room for 4 MiB, not for the 32 MiB file
        M[0, 0] = -1.0  # a page
        M[5] = -2.0  # a row: 16 KiB
        M[:, 7] = -3.0  # a column: a page of each row, 8 MiB charged (more than the room)
    assert M.backing_file not in (":memory:", str(path)), M.backing_file  # a file of its own (the column)
    N = pc.load(path)
    with pinned_room(4 << 20):
        N[0, 0] = -1.0
        N[5] = -2.0
        N[9, 100:200] = -4.0
        N[0, 1] = -5.0  # (its page written already)
    # Copy-on-write, no file; Windows charges the view's whole commit at the first write (and
    # counts it as private memory), so there the first write past the room still copies.
    assert (N.backing_file != str(path)) == (sys.platform == "win32"), N.backing_file
    want = ref.copy()
    want[0, 0], want[5], want[9, 100:200], want[0, 1] = -1.0, -2.0, -4.0, -5.0
    np.testing.assert_array_equal(np.asarray(N), want)
    want[:, 7] = -3.0
    want[9, 100:200], want[0, 1] = ref[9, 100:200], ref[0, 1]
    np.testing.assert_array_equal(np.asarray(M), want)
    np.testing.assert_array_equal(np.asarray(pc.load(path)), ref)  # the file is unchanged
    O = pc.load(path)
    pc.set_memory_limit(1 << 20)  # no room at all
    try:
        O[0, 0] = -1.0
    finally:
        pc.set_memory_limit(None)
    assert O.backing_file not in (":memory:", str(path)) and O[0, 0] == -1.0 and O[0, 1] == 1.0


def test_a_sprinkle_past_what_a_process_can_address_raises_the_documented_memory_error():
    # N = 2**60 said "vector::_M_default_append", n = 2**64 named the internal binding
    # (TypeError), density 1e20 NumPy's "lam value too large".
    for kw in ({"n": 2**60}, {"n": 2**64}, {"density": 1e19}, {"density": 1e20}):
        with pytest.raises(MemoryError, match="bytes for the points, more than a process can address"):
            _d2.sprinkle(seed=1, **kw)
    with pytest.raises(ValueError, match="too big"):
        pc.causal_matrix(2**62, populate=False)


def test_a_crafted_huge_shape_is_refused_at_load_and_ndarray_at_transposed_vector(tmp_path):
    """Load compared the payload with the storage size in 64-bit arithmetic, so a
    1 x 6 float64 file with cols = 2**61 + 6 (metadata CRC recomputed) loaded and read past its
    payload (a segfault); 2**32-scale and negative shapes raised RuntimeError."""
    import struct
    import zlib

    src = tmp_path / "ok.pycauset"
    pc.save(pc.matrix(np.arange(6.0).reshape(1, 6)), str(src))
    for key, value in ((b"cols", 2**61 + 6), (b"cols", 2**61), (b"rows", 2**32 + 2), (b"rows", -3)):
        b = bytearray(src.read_bytes())
        mo, ml = struct.unpack("<QQ", b[40:56])
        meta = bytearray(b[mo:mo + ml])
        i = meta.find(key + b"\x03") + len(key) + 1
        meta[i:i + 8] = struct.pack("<q", value)
        meta[24:28] = struct.pack("<I", zlib.crc32(bytes(meta[32:])))
        b[mo:mo + ml] = meta
        bad = tmp_path / "bad.pycauset"
        bad.write_bytes(bytes(b))
        with pytest.raises(ValueError, match="invalid file"):
            pc.load(str(bad))


def test_a_copied_or_pickled_causal_set_keeps_its_seed_and_coordinates():
    """copy.deepcopy and pickle of a sprinkled set (and of a random synthetic order)
    gave seed None and coordinates() raised "the matrix was written to after it was sprinkled":
    the copied matrix starts its own write count."""
    import copy
    import pickle

    c = pc.spacetime.MinkowskiDiamond(3).sprinkle(50, seed=4950)
    t = pc.synthetic.transitive_percolation(0.3, 40, seed=4974)
    for d in (copy.deepcopy(c), pickle.loads(pickle.dumps(c))):
        assert d.seed == 4950
        assert np.array_equal(d.coordinates(), c.coordinates())
    for d in (copy.deepcopy(t), pickle.loads(pickle.dumps(t))):
        assert d.seed == 4974
    with pytest.raises(ValueError, match="read-only"):
        copy.deepcopy(c).C[0, 49] = True  # copies are sets too: read-only


def test_a_loaded_identity_saves_again(tmp_path):
    """Saving an identity that was loaded from a file copied the
    source file's bytes past its header (its metadata block) in as a payload; since load refuses
    a payload under these classes (435), the second file did not load."""
    for k, o in enumerate((pc.identity(3), pc.identity(3) * 3, pc.identity((3, 5), dtype="int8"))):
        a, b = tmp_path / f"a{k}.pycauset", tmp_path / f"b{k}.pycauset"
        pc.save(o, a)
        pc.save(pc.load(a), b)
        r = pc.load(b)
        assert type(r) is type(o)
        np.testing.assert_array_equal(np.asarray(r), np.asarray(o))
        pc.save(r, a)  # over the file it came from
        np.testing.assert_array_equal(np.asarray(pc.load(a)), np.asarray(o))


def test_a_long_eigensolver_call_reports_ctrl_c_at_once(capsys):
    """Eigvalsh of a 10,000 x 10,000 complex matrix ran
    silently for minutes on a laptop and Ctrl-C did nothing until LAPACK ended. The routine now
    runs beside a watching thread: a progress line with an estimate, and on Ctrl-C a notice at
    once, then KeyboardInterrupt when the routine ends."""
    import _thread
    import threading

    rng = np.random.default_rng(5)
    # n = 1600: the routine lasts past every Ctrl-C below on any machine (about 1 s here, several
    # on CI's two threads), so the call never ends before its Ctrl-C.
    a = rng.standard_normal((1600, 1600)) + 1j * rng.standard_normal((1600, 1600))
    H = pc.matrix(a + a.conj().T)
    native = pc._native
    native._set_watch_from_elements(0.0)
    notice = "pycauset eigenvalues and vectors: stopping (Ctrl-C) when its current BLAS / LAPACK step ends"
    try:
        # A Ctrl-C that lands before the routine begins (the copy before it is slow under the
        # sanitizers: CI) stops the call there, without the notice: a later one is sent then.
        for delay in (0.05, 0.3):
            timer = threading.Timer(delay, _thread.interrupt_main)
            timer.start()
            try:
                with pytest.raises(KeyboardInterrupt):
                    pc.eigh(H)
            finally:
                timer.cancel()
                timer.join()
            err = capsys.readouterr().err
            if notice in err:
                break
    finally:
        native._set_watch_from_elements(262144.0)
    assert notice in err
    w = np.asarray(pc.eigvalsh(pc.matrix(np.diag([3.0, 1.0, 2.0]))))
    np.testing.assert_array_equal(w, [1.0, 2.0, 3.0])


def test_every_long_operation_draws_a_named_progress_bar_and_stops_at_ctrl_c(capsys):
    """catalog 456: a long
    call shows one line with the operation's name, a bar, the time spent and the time left (it
    showed "pycauset: 37% after ..." for parallel loops only, nothing for BLAS / LAPACK calls), and
    Ctrl-C stops it at its next check (a dense product ran 4 s past Ctrl-C, inv 11 s, a triangular
    integer product 12 s)."""
    import _thread
    import threading

    native = pc._native
    rng = np.random.default_rng(8)
    a = pc.matrix(rng.standard_normal((3500, 3500)))  # det: ~0.5 s here, several draws
    native._set_progress_after(0.0)
    native._set_watch_from_elements(0.0)
    try:
        pc.det(a)
        err = capsys.readouterr().err
        assert "pycauset determinant" in err and "[" in err and "spent" in err, err[-300:]
        # Ctrl-C during a dense product: its panels stop at the next one.
        b = pc.matrix(rng.standard_normal((4000, 4000)))
        threading.Timer(0.3, _thread.interrupt_main).start()
        t = time.perf_counter()
        previous = native._set_gemm_panel_flops(2e10)  # panels of a tenth of a second here
        try:
            with pytest.raises(KeyboardInterrupt):
                for _ in range(50):
                    pc.materialize(b @ b)
        finally:
            native._set_gemm_panel_flops(previous)
        assert time.perf_counter() - t < 20
        assert "stopping (Ctrl-C)" in capsys.readouterr().err
        np.testing.assert_allclose(np.asarray(pc.inv(pc.matrix(np.diag([2.0, 4.0])))), np.diag([0.5, 0.25]))
    finally:
        native._set_progress_after(5.0)
        native._set_watch_from_elements(262144.0)


def test_a_ctrl_c_raised_inside_the_progress_lines_write_still_stops_the_call(monkeypatch):
    """catalog 634: sys.stderr.write is Python code (pytest's capture), so a Ctrl-C pending when a
    progress line was written was raised inside the write, and PySys_WriteStderr dropped it: the
    call ran on to its end ("DID NOT RAISE" in the two tests above, under load). Here the write
    itself presses Ctrl-C, which lands inside it every time. The matrix grows until a line is written:
    det of 3,000 ends in 0.1 s on a fast machine, before the first line, and nothing was pressed."""
    import _thread

    class Stderr:
        def __init__(self):
            self.lines, self.pressed = [], False

        def write(self, text):
            if not self.pressed:
                self.pressed = True
                _thread.interrupt_main()
                for _ in range(100):  # bytecode: the pending Ctrl-C is raised here, inside the write
                    pass
            self.lines.append(text)
            return len(text)

        def flush(self):
            pass

    native = pc._native
    rng = np.random.default_rng(9)
    err, stopped = Stderr(), False
    monkeypatch.setattr(sys, "stderr", err)
    native._set_watch_from_elements(0.0)
    try:
        for n in (3000, 6000, 9000, 12000):
            native._set_progress_after(5.0)  # (no line from the import: the call under test is det)
            a = pc.matrix(rng.standard_normal((n, n)))
            native._set_progress_after(0.0)
            for _ in range(5):
                pc.det(a)
            if err.pressed:
                break
    except KeyboardInterrupt:
        stopped = True
    finally:
        native._set_progress_after(5.0)
        native._set_watch_from_elements(262144.0)
    assert err.pressed, "no progress line up to n = 12,000: Ctrl-C was never pressed"
    # (The KeyboardInterrupt comes from the call's next check, or from the loop if it had ended.)
    assert stopped, "Ctrl-C was pressed inside the line's write and lost"


@requires_lazy  # (eager, iD of 40,000 elements is a stored 12.8 GB matrix: 45 s, CI's lazy-0 step)
def test_the_progress_line_of_a_top_k_solve_never_goes_back(capsys):
    """The block solver's passes are many loops: each drew the bar from 0 to 100% (64%, 99%, 19%,
    ...). Its convergence now draws it (core::OwnProgress): the fraction never decreases."""

    native = pc._native
    # (The solve is watched at the default size threshold; a threshold of 0 would watch every
    # small call too, which with lazy results off took 45 s.)
    native._set_progress_after(0.0)
    try:
        iD = pc.pauli_jordan(_d2.sprinkle(40000, seed=2))
        capsys.readouterr()
        pc.eigh(iD, k=10)
        err = capsys.readouterr().err
    finally:
        native._set_progress_after(5.0)
    shares = [int(p) for p in re.findall(r"pycauset eigenvalues and vectors \[[#-]+\]\s+(\d+)%", err)]
    assert shares == sorted(shares), shares


def test_a_dense_lapack_call_that_cannot_fit_in_ram_is_refused_up_front():
    """R1: a full eigendecomposition, and every other dense LAPACK
    call (they copy the whole matrix into RAM with their workspace), that cannot fit in the free
    RAM above the memory reserve raises MemoryError up front, naming the call and the sizes, and
    for the eigen functions pointing to k (out of core); it swapped the machine instead."""
    import psutil

    a = pc.matrix(np.random.default_rng(0).standard_normal((2000, 2000)))
    previous = pc.get_memory_reserve()
    # Nothing left above it, whatever other processes free meanwhile (with "available - 20 MB"
    # the parallel suite's other processes freed more and a 35 MB solve fitted).
    pc.set_memory_reserve(int(psutil.virtual_memory().total))
    try:
        with pytest.raises(MemoryError, match="With k") as info:
            pc.eigvalsh(a)
        assert str(info.value).startswith("eigenvalues:") and "MB of RAM" in str(info.value)
        for f in (pc.inv, pc.det, pc.svd, pc.qr):
            with pytest.raises(MemoryError, match="refused rather than swap"):
                f(a)
    finally:
        pc.set_memory_reserve(previous)
    assert pc.eigvalsh(a).shape == (2000,)  # with the reserve back


def test_set_backing_dir_onto_a_file_leaves_the_old_root(tmp_path):
    """The directory is created before the engine switches to it: a failure leaves both the
    engine and the Python side on the old root."""
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    old = pc._storage_root()
    with pytest.raises(OSError):
        pc.set_backing_dir(str(blocker / "sub"))
    assert pc._storage_root() == old
    m = pc.zeros((4, 4), storage="disk")
    assert m.shape == (4, 4)
