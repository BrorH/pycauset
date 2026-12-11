"""MkDocs hook: `[[` inside code stays code.

The roamlinks plugin turns `[[target|text]]` into a link and does not skip code, so printed
nested arrays (`DenseMatrix([[4., 1.], ...`) and literals (`pc.matrix([[1, 2]])`) broke the
build or rendered as links. Before any plugin reads a page, `[[` / `]]` inside fenced blocks and
inline code are swapped for placeholders (one identifier each, which the syntax highlighter
keeps whole); the rendered HTML gets them back.
"""
from __future__ import annotations

import re

from mkdocs.plugins import event_priority

_OPEN, _CLOSE = "PYCAUSETLBRACKETS", "PYCAUSETRBRACKETS"
_FENCE = re.compile(r"(^[ \t]*```.*?^[ \t]*```[ \t]*$)", re.S | re.M)
_INLINE = re.compile(r"(`[^`\n]+`)")


def _protect(text: str) -> str:
    return text.replace("[[", _OPEN).replace("]]", _CLOSE)


@event_priority(100)  # before roamlinks
def on_page_markdown(markdown: str, **kwargs) -> str:
    parts = _FENCE.split(markdown)
    for i, part in enumerate(parts):
        if i % 2:  # a fenced block
            parts[i] = _protect(part)
        else:
            parts[i] = _INLINE.sub(lambda m: _protect(m.group(1)), part)
    return "".join(parts)


def on_page_content(html: str, **kwargs) -> str:
    return html.replace(_OPEN, "[[").replace(_CLOSE, "]]")
