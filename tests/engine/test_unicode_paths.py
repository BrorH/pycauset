"""Non-ASCII directories (hidden.md 5): the engine read UTF-8 path strings in the ANSI code page
under MSVC, so a working directory or backing dir such as `C:\\Users\\Bjørn` became another
directory (`BjÃ¸rn`), an access error, or a conversion error. Runs on CI's Windows runner."""
import os
import subprocess
import sys
import textwrap

NAME = "Bjørn Δ ü"


def test_a_non_ascii_working_directory_and_backing_dir(tmp_path):
    work = tmp_path / NAME
    work.mkdir()
    script = textwrap.dedent("""
        import os, pickle, numpy as np, pycauset as pc
        m = pc.matrix(np.arange(16.0).reshape(4, 4), storage="disk")   # in ./.pycauset
        assert os.path.isdir(".pycauset"), os.listdir(".")
        np.testing.assert_array_equal(np.asarray(m), np.arange(16.0).reshape(4, 4))
        pc.set_backing_dir("Δ backing ø")
        v = pc.vector(np.arange(5.0), storage="disk")
        assert os.path.isdir("Δ backing ø")
        f = v.backing_file
        assert os.path.basename(os.path.dirname(f)) == "Δ backing ø", f
        pc.save(m, "matrice é.pycauset")
        np.testing.assert_array_equal(np.asarray(pc.load("matrice é.pycauset")), np.asarray(m))
        np.testing.assert_array_equal(np.asarray(pickle.loads(pickle.dumps(v))), np.arange(5.0))
        del m, v
        print("ok")
    """)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), "PYTHONUTF8": "0"}
    r = subprocess.run([sys.executable, "-c", script], cwd=work, env=env, capture_output=True, text=True,
                       encoding="utf-8")
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr
    # Nothing was created beside the directory under a mis-decoded name.
    assert sorted(os.listdir(tmp_path)) == [NAME]
    assert ".pycauset" in os.listdir(work) and "Δ backing ø" in os.listdir(work)
