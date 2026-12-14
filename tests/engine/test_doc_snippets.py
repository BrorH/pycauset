"""The Python code of every documentation page runs: README.md, the guides and the
API pages. A page's blocks run top to bottom as one script, starting at the first block
that imports something; blocks before it are signatures (an API page opens with one).

Two kinds of block: ```python is code (run as written), ```pycon is an interactive session
(`>>>` and `...` lines, each followed by what Python prints): it runs as a doctest, so the
output shown on the page is checked against the real one (`...` in an output line matches
anything; whitespace is normalised)."""
from __future__ import annotations

import doctest
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_PAGES = [ROOT / "README.md", ROOT / "documentation" / "index.md",
          *sorted((ROOT / "documentation" / "guides").rglob("*.md")),
          *sorted((ROOT / "documentation" / "docs").rglob("*.md"))]


_BLOCK = re.compile(r"```(python|pycon)\n(.*?)```", re.S)
_IMPORT = re.compile(r"^\s*(>>> )?(import|from) ", re.M)


def _code(page: pathlib.Path) -> list[tuple[str, str]]:
    """The page's (kind, text) blocks from the first one that imports something."""
    blocks = _BLOCK.findall(page.read_text(encoding="utf-8"))
    first = next((i for i, (_, b) in enumerate(blocks) if _IMPORT.search(b)), None)
    return [] if first is None else blocks[first:]


CHECKED = [str(p.relative_to(ROOT)) for p in _PAGES if _code(p)]


def test_every_page_with_python_code_is_run():
    """A page whose Python the test above cannot run is a page whose examples nobody checks: the
    pauli_jordan page's `>>>` example failed (NumPy refuses bool subtraction) and was skipped, as
    its blocks import nothing outside a `>>>` line. Python blocks are plain code, and a page with
    examples (more than its signature block) imports what they use."""
    unchecked = []
    for page in _PAGES:
        blocks = _BLOCK.findall(page.read_text(encoding="utf-8"))
        if any(kind == "python" and re.search(r"^\s*>>>", b, re.M) for kind, b in blocks):
            unchecked.append(f"{page.relative_to(ROOT)}: a `>>>` session in a python block (fence it as pycon)")
        elif len(blocks) > 1 and not _code(page):
            unchecked.append(f"{page.relative_to(ROOT)}: Python blocks but no import (nothing runs)")
    assert not unchecked, "\n".join(unchecked)


def _forbid_display(monkeypatch) -> bool:
    """No snippet opens a window or a browser tab (run as written, the Visualization guide opens
    one per `.show()`). Plotly's `show` does nothing, as `fig.show()` and as `plotly.io.show(fig)`
    (patching `Figure.show` alone left the second), and anything else that reaches the web
    browser (`write_html(auto_open=True)`, `plotly.offline.plot`, a renderer's
    `webbrowser.get().open`) fails the test. Returns whether Plotly is installed."""
    import webbrowser

    def refuse(*args, **kwargs):
        raise AssertionError("a documentation snippet tried to open a web browser")

    for name in ("open", "open_new", "open_new_tab", "get"):
        monkeypatch.setattr(webbrowser, name, refuse)
    try:
        import plotly.basedatatypes
        import plotly.io
    except ImportError:
        return False
    monkeypatch.setattr(plotly.io, "show", lambda *a, **k: None)
    monkeypatch.setattr(plotly.basedatatypes.BaseFigure, "show", lambda self, *a, **k: None)
    return True


def test_snippets_cannot_open_a_browser(monkeypatch):
    # The guard the snippets run under: every route to a display is stubbed or refused.
    has_plotly = _forbid_display(monkeypatch)
    import webbrowser

    with pytest.raises(AssertionError, match="web browser"):
        webbrowser.open("about:blank")
    with pytest.raises(AssertionError, match="web browser"):
        webbrowser.get()
    if has_plotly:
        import plotly.graph_objects as go
        import plotly.io

        go.Figure().show()
        plotly.io.show(go.Figure(), renderer="browser")


def _run(blocks: list[tuple[str, str]], page: str) -> None:
    """The page's blocks in order in one namespace: code runs, a session runs as a doctest."""
    globs: dict = {"__name__": "__doc_snippet__"}
    flags = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
    for k, (kind, text) in enumerate(blocks):
        if kind == "python":
            exec(compile(text, f"{page} block {k}", "exec"), globs)
            continue
        test = doctest.DocTestParser().get_doctest(text, globs, f"{page} block {k}", page, 0)
        out: list[str] = []
        runner = doctest.DocTestRunner(optionflags=flags)
        runner.run(test, out=out.append, clear_globs=False)
        globs.update(test.globs)  # (a DocTest runs in a copy of the namespace it is given)
        assert not runner.failures, "".join(out)


@pytest.mark.parametrize("page", CHECKED)
def test_guide_code_runs(page, tmp_path, monkeypatch):
    blocks = _code(ROOT / page)
    monkeypatch.chdir(tmp_path)  # files the guide writes land in a temporary directory
    has_plotly = _forbid_display(monkeypatch)  # guides call fig.show(); no window in tests
    import warnings

    import pycauset as pc

    root, threshold, lazy = pc._storage_root(), pc.get_memory_threshold(), pc._native._get_lazy()
    threads, reserve = pc.get_num_threads(), pc.get_memory_reserve()
    progress = pc.set_progress(True)  # (returns the previous setting)
    pc.set_progress(progress)
    pc._native._set_lazy(True)  # the pages describe the default (PYCAUSET_LAZY=0 runs too)
    try:
        _run(blocks, page)
    except ImportError as e:  # plotly is a dependency; a source checkout may lack it
        if has_plotly or "plotly" not in str(e):
            raise
        pytest.skip(f"{page} plots: plotly is not installed")
    finally:  # guides change global settings; restore them
        pc._native._set_lazy(lazy)
        pc.set_num_threads(threads)  # (two pages set it: the rest of the run kept their count)
        pc.debug_mode = False
        pc.set_progress(progress)  # (the Linear Algebra guide turns the progress line off)
        pc.set_memory_threshold(threshold)
        pc.set_memory_reserve(reserve)  # (the Storage guide leaves 4 GiB to the machine)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pc.set_backing_dir(root)


def test_a_session_is_checked_against_its_shown_output():
    """A ```pycon block's outputs are compared with what Python prints: a wrong one fails."""
    good = [("pycon", ">>> import pycauset as pc\n>>> int(pc.sum(pc.matrix([ [1, 2], [3, 4] ])))\n10\n")]
    _run(good, "good")
    bad = [("pycon", ">>> 1 + 1\n3\n")]
    with pytest.raises(AssertionError, match="Expected"):
        _run(bad, "bad")
