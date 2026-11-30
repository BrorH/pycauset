"""The type stub against the runtime (review 3.8 C-9): the class section is generated from the
bindings (tools/gen_stub.py), mypy's stubtest finds no difference beyond its allowlist, and mypy
resolves the types of a small use file."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STUB = ROOT / "python" / "pycauset" / "__init__.pyi"
TYPING = ROOT / "tests" / "typing"


def _env() -> dict:
    """The subprocesses import the pycauset this test run imported: the source tree's `python/`
    in development, the installed package in CI (`-o pythonpath=`; a checkout's `python/` has no
    extension there, so putting it first made the import fail)."""
    import pycauset

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(pycauset.__file__).resolve().parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _stubs_only(tmp_path: Path) -> Path:
    """The stub alone (mypy would type-check the package's .py files beside it), with
    placeholder stubs for the submodules it imports."""
    pkg = tmp_path / "stubs" / "pycauset"
    pkg.mkdir(parents=True)
    shutil.copy(STUB, pkg / "__init__.pyi")
    for sub in ("spacetime", "synthetic", "vis"):
        (pkg / f"{sub}.pyi").write_text("from typing import Any\ndef __getattr__(name: str) -> Any: ...\n")
    return pkg.parent


def test_3_8_C9_stub_classes_are_generated_from_the_bindings():
    pytest.importorskip("pybind11_stubgen")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "gen_stub.py"), "--check"], env=_env(),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_3_8_C9_stubtest_agrees_with_the_runtime(tmp_path):
    pytest.importorskip("mypy")
    import pycauset

    stubs = _stubs_only(tmp_path)
    allowlist = tmp_path / "allowlist.txt"
    text = (TYPING / "stubtest_allowlist.txt").read_text()
    from importlib.machinery import EXTENSION_SUFFIXES

    libs = Path(pycauset.__file__).parent.glob("libscipy_openblas64_*")
    if any(p.name.endswith(tuple(EXTENSION_SUFFIXES)) for p in libs):
        # The OpenBLAS library installed beside the engine (source installs, CMakeLists): a .so
        # name makes it look like a submodule (macOS's .dylib does not). Only where it is there
        # (an allowlist entry that matches nothing is an error: CI's macOS run, session 11).
        text += "\npycauset\\.libscipy_openblas64_.*\n"
    allowlist.write_text(text)
    r = subprocess.run(
        [sys.executable, "-m", "mypy.stubtest", "pycauset",
         "--mypy-config-file", os.devnull, "--allowlist", str(allowlist)],
        cwd=stubs, env=_env(), capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


def test_3_8_C9_mypy_resolves_the_stub(tmp_path):
    pytest.importorskip("mypy")
    stubs = _stubs_only(tmp_path)
    use = TYPING / "use.py"
    env = _env()
    env["MYPYPATH"] = str(stubs)
    r = subprocess.run([sys.executable, "-m", "mypy", "--config-file", os.devnull, "--no-incremental",
                        "--follow-imports", "silent", str(use)], cwd=tmp_path, env=env, capture_output=True, text=True)
    revealed = {
        int(m.group(1)): m.group(2) for m in re.finditer(r"use\.py:(\d+): note: Revealed type is \"(.*)\"", r.stdout)
    }
    expected = {i + 1: m.group(1) for i, line in enumerate(use.read_text().splitlines())
                if (m := re.search(r"# R: (.*)$", line))}
    assert expected and revealed == expected, r.stdout
    errors = [ln for ln in r.stdout.splitlines() if ": error:" in ln]
    assert not errors, errors
