"""MkDocs hook: the causal set builder on the documentation site.

The page is one file, python/pycauset/_web/builder.html, which pc.build serves from Python; the
site serves the same file at builder/ (without a Python session: no "Send to Python").
"""
from __future__ import annotations

import shutil
from pathlib import Path

_PAGE = Path(__file__).resolve().parents[2] / "python" / "pycauset" / "_web" / "builder.html"


def on_post_build(config, **kwargs) -> None:
    out = Path(config["site_dir"]) / "builder"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_PAGE, out / "index.html")
