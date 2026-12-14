"""pc.draw: the builder page served from Python, and the set it sends back (the HTTP protocol;
the page itself is checked in a headless browser by tools/check_builder.js)."""
import json
import threading
import urllib.error
import urllib.request

import pycauset as pc
from pycauset._internal.api import draw as draw_mod

import numpy as np
import pytest


def _start(c=None):
    s = draw_mod._Session(c)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("result", s.wait()), daemon=True)
    t.start()
    return s, t, out


def _post(s, body, token=None):
    data = json.dumps(dict(body, token=s.token if token is None else token)).encode()
    req = urllib.request.Request(s.url + "submit", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def _session_of(s):
    with urllib.request.urlopen(s.url, timeout=10) as r:
        page = r.read().decode()
    start = page.index("window.PYCAUSET_SESSION = ") + len("window.PYCAUSET_SESSION = ")
    return json.loads(page[start:page.index(";\n", start)])


def test_drawn_relations_come_back_as_a_set():
    s, t, out = _start()
    assert _session_of(s)["token"] == s.token
    M = [[0, 1, 1, 1], [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0]]
    assert _post(s, {"action": "send", "mode": "rel", "matrix": M})[0] == 200
    t.join(10)
    c = out["result"]
    assert isinstance(c, pc.CausalSet) and c.n == 4
    np.testing.assert_array_equal(pc.to_numpy(c.C).astype(int), M)
    assert c.C.writeable  # a set made from its matrix


def test_light_cone_points_come_back_as_a_set_of_points():
    s, t, out = _start()
    pts = [[0.2, 0.0], [0.5, 0.1], [0.55, -0.3], [0.8, 0.05]]
    assert _post(s, {"action": "send", "mode": "cone", "points": pts, "matrix": []})[0] == 200
    t.join(10)
    c = out["result"]
    np.testing.assert_array_equal(np.asarray(c.coordinates()), pts)
    assert c.spacetime == pc.spacetime.MinkowskiDiamond(2) and c.seed is None
    st = pc.spacetime.MinkowskiDiamond(2)
    for i in range(4):
        for j in range(i + 1, 4):
            assert bool(c.C[i, j]) == st.is_causal(pts[i], pts[j])


def test_kept_labels_come_back_with_the_set():
    s, t, out = _start()
    M = [[0, 1, 1], [0, 0, 0], [0, 0, 0]]
    assert _post(s, {"action": "send", "mode": "rel", "matrix": M, "labels": [2, 0, 1]})[0] == 200
    t.join(10)
    c = out["result"]
    assert list(c.labels) == [2, 0, 1]
    np.testing.assert_array_equal(pc.to_numpy(c.C).astype(int), M)
    # Points: the page sends them in time order; the labels follow the points.
    s, t, out = _start()
    pts = [[0.2, 0.0], [0.6, 0.1], [0.5, -0.2]]
    assert _post(s, {"action": "send", "mode": "cone", "points": pts, "labels": [0, 1, 2]})[0] == 200
    t.join(10)
    c = out["result"]
    np.testing.assert_array_equal(np.asarray(c.coordinates()), [pts[0], pts[2], pts[1]])
    assert list(c.labels) == [0, 2, 1]
    # A set with labels starts the page with them.
    s, t, out = _start(c)
    assert _session_of(s)["initial"]["labels"] == [0, 2, 1]
    _post(s, {"action": "cancel"})
    t.join(10)
    s, t, out = _start()
    code, msg = _post(s, {"action": "send", "mode": "rel", "matrix": M, "labels": [0, 0, 1]})
    assert code == 400 and "distinct" in msg
    _post(s, {"action": "cancel"})
    t.join(10)


def _save(s, body):
    data = json.dumps(dict(body, token=s.token, action="save")).encode()
    req = urllib.request.Request(s.url + "submit", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_the_page_saves_pycauset_files_and_the_session_stays_open(tmp_path):
    s, t, out = _start()
    M = [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
    code, data = _save(s, {"what": "matrix", "mode": "rel", "matrix": M})
    assert code == 200 and data[:8] == b"PYCAUSET"
    (tmp_path / "m.pycauset").write_bytes(data)
    m = pc.load(tmp_path / "m.pycauset", verify=True)
    assert isinstance(m, pc.TriangularMatrix)
    np.testing.assert_array_equal(pc.to_numpy(m).astype(int), M)
    code, data = _save(s, {"what": "set", "mode": "rel", "matrix": M, "labels": [2, 0, 1]})
    (tmp_path / "c.pycauset").write_bytes(data)
    c = pc.load(tmp_path / "c.pycauset", verify=True)
    assert isinstance(c, pc.CausalSet) and list(c.labels) == [2, 0, 1]
    pts = [[0.2, 0.0], [0.5, 0.1], [0.8, 0.05]]
    code, data = _save(s, {"what": "set", "mode": "cone", "points": pts})
    (tmp_path / "p.pycauset").write_bytes(data)
    np.testing.assert_array_equal(np.asarray(pc.load(tmp_path / "p.pycauset").coordinates()), pts)
    code, msg = _save(s, {"what": "nothing", "mode": "rel", "matrix": M})
    assert code == 400 and b"what" in msg
    code, msg = _save(s, {"what": "set", "mode": "rel", "matrix": [[0, 0], [1, 0]]})
    assert code == 400 and b"natural_labelling" in msg
    assert not s.done.is_set()
    _post(s, {"action": "cancel"})
    t.join(10)
    assert out["result"] is None


def test_the_session_refuses_strangers_and_bad_sets_and_stays_open():
    s, t, out = _start()
    assert _post(s, {"action": "cancel"}, token="nope")[0] == 403
    code, msg = _post(s, {"action": "send", "mode": "rel", "matrix": [[0, 0], [1, 0]]})
    assert code == 400 and "natural_labelling" in msg
    code, msg = _post(s, {"action": "send", "mode": "cone", "points": [[0.5, 0.9]]})
    assert code == 400 and "inside the diamond" in msg
    assert not s.done.is_set()
    assert _post(s, {"action": "cancel"})[0] == 200
    t.join(10)
    assert out["result"] is None
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(s.url, timeout=2)  # the server has stopped


def test_a_set_to_start_from():
    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(12, seed=3)
    s, t, out = _start(c)
    init = _session_of(s)["initial"]
    np.testing.assert_array_equal(init["points"], np.asarray(c.coordinates()))
    np.testing.assert_array_equal(init["matrix"], pc.to_numpy(c.C).astype(int))
    _post(s, {"action": "cancel"})
    t.join(10)
    d = pc.causet(pc.causal_matrix(np.triu(np.ones((3, 3), bool), 1)))
    s, t, out = _start(d)
    assert _session_of(s)["initial"]["points"] is None
    _post(s, {"action": "cancel"})
    t.join(10)
    with pytest.raises(ValueError, match="small sets"):
        draw_mod._Session(pc.spacetime.MinkowskiDiamond(2).sprinkle(501, seed=1))
    with pytest.raises(TypeError, match="CausalSet"):
        draw_mod._Session(np.zeros((2, 2)))


def _node_with_playwright():
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        return None
    ok = subprocess.run([node, "-e", "require('playwright')"], capture_output=True).returncode == 0
    return node if ok else None


@pytest.mark.skipif(_node_with_playwright() is None, reason="needs Node and Playwright (a headless browser)")
def test_the_page_in_a_headless_browser_on_a_desktop_and_a_phone():
    import subprocess
    from pathlib import Path

    tool = Path(__file__).resolve().parents[2] / "tools" / "check_builder.js"
    r = subprocess.run([_node_with_playwright(), str(tool)], capture_output=True, text=True, timeout=180)
    assert r.returncode == 0 and "ok" in r.stdout, r.stdout + r.stderr


@pytest.mark.skipif(_node_with_playwright() is None, reason="needs Node and Playwright (a headless browser)")
def test_a_set_drawn_in_the_browser_reaches_python(tmp_path):
    import subprocess
    from pathlib import Path

    s, t, out = _start()
    tool = Path(__file__).resolve().parents[2] / "tools" / "check_builder.js"
    saves = tmp_path
    r = subprocess.run([_node_with_playwright(), str(tool), s.url, "--send", "--saves", str(saves)],
                       capture_output=True, text=True, timeout=180)
    t.join(10)
    assert r.returncode == 0, r.stdout + r.stderr
    c = out["result"]
    assert c.n == 4 and int(pc.sum(c.C)) == 4 and len(c.longest_chain()) == 3
    assert list(c.labels) == [0, 1, 3, 2]  # kept while a point moved past another
    # The files the page downloaded: the same set, and its causal matrix.
    saved = pc.load(saves / "causal_set.pycauset", verify=True)
    assert list(saved.labels) == [0, 1, 3, 2]
    np.testing.assert_array_equal(pc.to_numpy(saved.C), pc.to_numpy(c.C))
    np.testing.assert_array_equal(pc.to_numpy(pc.load(saves / "causal_matrix.pycauset", verify=True)), pc.to_numpy(c.C))
