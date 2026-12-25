"""Bror's sign-off (documentation/dev/design/SIGNOFF.md): the report `check_pr_rules.py --only signoff`
writes is empty, byte for byte, for a PR without an exception to the shared layers (bror-signoff.yml
turns that green), and names the exception otherwise (yellow until Bror signs off).

A stray newline once turned every PR yellow; the first test holds that shut."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_layers  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the repository's git history")


def git(*args: str, env: dict | None = None, data: str | None = None) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, input=data,
                          env={**os.environ, **(env or {})}).stdout.strip()


def report(base: str, head: str) -> bytes:
    return subprocess.run([sys.executable, "tools/check_pr_rules.py", base, head, "--only", "signoff"],
                          cwd=ROOT, capture_output=True, check=True).stdout


def test_no_exception_is_empty():
    assert report("HEAD", "HEAD") == b""


def test_a_legacy_list_addition_asks_for_bror(tmp_path):
    path = check_layers.legacy_lists()[0]
    blob = git("hash-object", "-w", "--stdin", data=git("show", f"HEAD:{path}") + '\n"src/math/Planted.cpp",\n')
    env = {"GIT_INDEX_FILE": str(tmp_path / "index")}
    git("read-tree", "HEAD", env=env)
    git("update-index", "--cacheinfo", f"100644,{blob},{path}", env=env)
    tree = git("write-tree", env=env)
    head = git("commit-tree", tree, "-p", "HEAD", "-m", "planted exception", env={
        "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.invalid"})
    text = report("HEAD", head).decode()
    assert text.startswith("## This PR needs Bror personally")
    assert "src/math/Planted.cpp" in text
