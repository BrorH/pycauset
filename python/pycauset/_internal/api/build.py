"""pc.build: the causal set builder (a page in the browser) from Python, and its set back.

The page is `pycauset/_web/builder.html`, the same file the documentation site serves. Here a
small HTTP server on 127.0.0.1 (a free port, a daemon thread) serves it with a session: a token,
the set to start from, and where to send the result. "Send to Python" posts the drawn set; it
is built here (by the engine: the page's own analysis is for display) and returned.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..context import native

_PAGE = Path(__file__).resolve().parents[2] / "_web" / "builder.html"
_MARKER = "/*PYCAUSET_SESSION*/"
MAX_ELEMENTS = 500  # the page recomputes everything on each edit: small sets only
_MAX_BODY = 32 << 20
DRAWN = "Drawn with pc.build()"  # CausalSet.drawn of a set the page drew or changed


def _initial(c) -> dict | None:
    """The page's starting set for causal set `c`: its causal matrix, and its points when it
    was sprinkled into the 2D Minkowski diamond, the page's only spacetime (they are drawn
    where they are, the order from the light cones). Any other set goes as its matrix."""
    if c is None:
        return None
    from ...causet import CausalSet

    if not isinstance(c, CausalSet):
        raise TypeError(f"build: a CausalSet (or nothing, to start empty), not {type(c).__name__}")
    if c.n > MAX_ELEMENTS:
        raise ValueError(f"build: the builder is for small sets (at most {MAX_ELEMENTS} elements); this one has {c.n}")
    import pycauset as pc

    matrix = pc.to_numpy(c.C).astype(np.int8).tolist()
    from ...spacetime import MinkowskiDiamond

    points = None
    if c._points is not None and type(c.spacetime) is MinkowskiDiamond and c.spacetime.dimension() == 2:
        points = np.asarray(c.coordinates()).tolist()
    labels = None if c._labels is None else c._labels.tolist()
    return {"matrix": matrix, "points": points, "labels": labels}


def _set_of(payload: dict):
    """The CausalSet the page sent: points in the 2D diamond (its spacetime), or a causal
    matrix in natural labelling (drawn relations), checked as an order; with the page's labels
    when they were kept or the points' names ("labels": each element's label or name, in that
    order)."""
    import pycauset as pc

    from ...causet import CausalSet, _labels_array
    from ...spacetime import MinkowskiDiamond

    labels = payload.get("labels")
    if payload.get("mode") == "cone":
        pts = np.asarray(payload.get("points"), dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or not len(pts):
            raise ValueError("the points must be n rows of (t, x)")
        if len(pts) > MAX_ELEMENTS:
            raise ValueError(f"at most {MAX_ELEMENTS} elements")
        st = MinkowskiDiamond(2)
        if not np.isfinite(pts).all() or not st._inside(pts).all():
            raise ValueError("every point must lie inside the diamond")
        order = np.argsort(pts[:, 0], kind="stable")
        pts = np.ascontiguousarray(pts[order])
        c = CausalSet._from_points(st, native._EmbeddedPoints(st._native_spacetime(), pts), None)
        if labels is not None:
            kept = _labels_array(labels, len(pts), "build")[order]
            kept.flags.writeable = False
            c._labels = kept
        return c
    matrix = payload.get("matrix")
    if not isinstance(matrix, list) or len(matrix) > MAX_ELEMENTS:
        raise ValueError(f"the matrix must be a list of at most {MAX_ELEMENTS} rows")
    if not matrix:
        raise ValueError("the set is empty: add a point first")
    return pc.causet(matrix, labels=labels)


class _Session:
    """One builder page and its answer."""

    def __init__(self, c=None):
        # Imported here, not with pycauset: http.server and secrets (http.client, email, ssl)
        # were 20 ms of the package's 50 ms of import time, for a page few sessions open.
        import secrets
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.token = secrets.token_urlsafe(18)
        self.start, initial = c, _initial(c)
        session = {"token": self.token, "submit": "/submit", "initial": initial}
        page = _PAGE.read_text(encoding="utf-8")
        if _MARKER not in page:
            raise RuntimeError(f"build: {_PAGE} has no session marker")
        script = "window.PYCAUSET_SESSION = " + json.dumps(session).replace("</", "<\\/") + ";"
        self.page = page.replace(_MARKER, script, 1).encode("utf-8")
        self.done = threading.Event()
        self.result = None
        session_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def _reply(self, code: int, body: bytes, kind: str = "text/plain; charset=utf-8"):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.split("?")[0] in ("/", "/index.html"):
                    self._reply(200, session_ref.page, "text/html; charset=utf-8")
                else:
                    self._reply(404, b"not found")

            def do_POST(self):
                if self.path != "/submit":
                    return self._reply(404, b"not found")
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = -1
                if not 0 < length <= _MAX_BODY:
                    return self._reply(413, b"bad length")
                try:
                    payload = json.loads(self.rfile.read(length))
                except ValueError:
                    return self._reply(400, b"not JSON")
                if not isinstance(payload, dict) or not secrets.compare_digest(str(payload.get("token", "")),
                                                                               session_ref.token):
                    return self._reply(403, b"not this session")
                if session_ref.done.is_set():
                    return self._reply(409, b"this session has ended")
                if payload.get("action") == "cancel":
                    session_ref.result = None
                    session_ref.done.set()
                    return self._reply(200, b"cancelled")
                try:
                    got = _set_of(payload)
                    # Drawn here unless sent back as it came (then it keeps its own note).
                    same = session_ref.start is not None and _initial(got) == initial
                    got._drawn = session_ref.start._drawn if same else DRAWN
                    session_ref.result = got
                except Exception as e:  # noqa: BLE001 (the page shows the reason; the session stays open)
                    return self._reply(400, str(e).encode("utf-8"))
                session_ref.done.set()
                return self._reply(200, b"received")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        self.thread = threading.Thread(target=self.server.serve_forever, name="pycauset-build", daemon=True)
        self.thread.start()

    def wait(self):
        """The set sent from the page (None when cancelled); the server stops either way."""
        try:
            while not self.done.wait(0.25):  # in slices: Ctrl-C reaches Python
                pass
            return self.result
        finally:
            self.close()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"


def build(c: Any = None, *, open_browser: bool = True) -> Any:
    """Draw a small causal set in the browser, and get it back as a `CausalSet`.

    Opens the causal set builder: a page where you place points and draw relations (or let the
    light cones of 2D Minkowski space decide them), with the Hasse diagram, the causal matrix,
    links, a longest chain, layers, pasts, futures and intervals, and the matrix to copy. "Send
    to Python" returns the set here; "Cancel" returns None. "Save matrix" and "Save causal set"
    download `.pycauset` files of it (as `pycauset.save` of `c.C`, or of the set, writes them),
    without ending the session. The same page is on the documentation site, without the Python
    session.

    Parameters
    ----------
    c : CausalSet or None
        A set to start from (at most 500 elements): a sprinkle into the 2D
        `MinkowskiDiamond` is drawn at its points with the light cones, any other as its Hasse
        diagram in layers; labels it has
        (`c.labels`) are kept, and names (a poset string's) are shown on the points. None starts
        with the last set drawn in this browser (or an example).
    open_browser : bool
        Open the page: in a browser tab, or inline in a Jupyter notebook. False only prints its
        address (to open it yourself, for example on another machine through a tunnel).

    Returns
    -------
    CausalSet or None
        The set sent from the page: drawn relations give a set built from its causal matrix
        (natural labelling: the page numbers the elements upwards), light cones a set of stored
        points in `MinkowskiDiamond(2)`, the order computed by the engine. Labels kept on the
        page, or the points' names, come back as `c.labels`. `c.drawn` is "Drawn with
        pc.build()" (saved with the set; `c.drawn = None` removes it), unless the set sent back
        is the one given, unchanged: it then keeps that set's note. None when cancelled.

    Notes
    -----
    The call waits until the page sends or cancels (Ctrl-C stops waiting). The page is served
    by a small HTTP server on 127.0.0.1 only, on a free port, for this call; a random token
    ties the page to the call.

    Examples
    --------
    import pycauset as pc

    # c = pc.build()                       # draw from scratch
    # c = pc.build(pc.spacetime.MinkowskiDiamond(2).sprinkle(20, seed=1))   # start from a sprinkle

    See Also
    --------
    causet : a causal set from a causal matrix
    plot_hasse : a set's Hasse diagram (Plotly)
    [[guides/Causal Sets.md|Causal Sets]]
    """
    if not isinstance(open_browser, bool):
        raise TypeError(f"build: open_browser must be a bool, not {type(open_browser).__name__}")
    session = _Session(c)
    if open_browser and _in_notebook():
        from IPython.display import IFrame, display

        display(IFrame(session.url, width="100%", height=720))
    elif open_browser:
        import webbrowser

        if not webbrowser.open(session.url):
            print(f"pycauset: open {session.url} in a browser to draw the set")
    else:
        print(f"pycauset: open {session.url} in a browser to draw the set")
    return session.wait()
