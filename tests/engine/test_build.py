"""pc.build: the builder page served from Python, and the set it sends back (the HTTP protocol;
the page itself is checked in a headless browser by tools/check_builder.js)."""
import functools
import json
import re
import threading
import urllib.error
import urllib.request

import pycauset as pc
from pycauset._internal.api import build as build_mod

import numpy as np
import pytest


def _start(c=None):
    s = build_mod._Session(c)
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


@functools.lru_cache(maxsize=1)
def _node_with_playwright():
    """Node, when it finds Playwright from the repository (where CI installs it, and where
    tools/check_builder.js resolves it), whatever directory an earlier test moved to."""
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        return None
    root = Path(__file__).resolve().parents[2]
    ok = subprocess.run([node, "-e", "require('playwright')"], capture_output=True, cwd=root).returncode == 0
    return node if ok else None


@pytest.mark.skipif(_node_with_playwright() is None, reason="needs Node and Playwright (a headless browser)")
def test_the_pages_pycauset_files_are_the_engines(tmp_path):
    """The page writes .pycauset files itself (it has no engine on the documentation site): the
    same payload, sections and metadata as pycauset.save, and they load with verify=True."""
    import subprocess
    from pathlib import Path

    from pycauset._internal import container

    rng = np.random.default_rng(7)
    sprinkled = pc.spacetime.MinkowskiDiamond(2).sprinkle(150, seed=5)
    C = pc.to_numpy(sprinkled.C).astype(int).tolist()
    pts = np.asarray(sprinkled.coordinates()).tolist()
    perm = [int(v) for v in rng.permutation(150)]
    cases = [
        {"name": "matrix", "what": "matrix", "C": C, "points": None, "labels": None},
        {"name": "set", "what": "set", "C": C, "points": None, "labels": None},
        {"name": "set_labels", "what": "set", "C": C, "points": None, "labels": perm},
        {"name": "points", "what": "set", "C": C, "points": pts, "labels": None},
        {"name": "points_labels", "what": "set", "C": C, "points": pts, "labels": perm},
        {"name": "small", "what": "matrix", "C": [[0, 1, 1], [0, 0, 1], [0, 0, 0]], "points": None, "labels": None},
        {"name": "one", "what": "set", "C": [[0]], "points": None, "labels": None},
        {"name": "set_names", "what": "set", "C": C, "points": None, "labels": None, "names": [f"e{v}" for v in perm]},
        {"name": "points_names", "what": "set", "C": C, "points": pts, "labels": None,
         "names": [f"p{v}" for v in perm]},
    ]
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    tool = Path(__file__).resolve().parents[2] / "tools" / "check_builder.js"
    r = subprocess.run([_node_with_playwright(), str(tool), "--files", str(tmp_path / "cases.json"), str(tmp_path)],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    ignored = {"payload_uuid", "derived", "derived_engine", "derived_for", "writer", "created", "drawn"}
    for case in cases:
        page = tmp_path / (case["name"] + ".pycauset")
        payload = {"mode": "cone" if case["points"] else "rel", "matrix": case["C"], "points": case["points"],
                   "labels": case.get("names") or case["labels"]}
        c = build_mod._set_of(payload)
        engine = tmp_path / (case["name"] + "_engine.pycauset")
        pc.save(c.C if case["what"] == "matrix" else c, engine)
        slots, metas = [], []
        for f in (page, engine):
            slot, _, meta = container._read_active_slot_and_typed_metadata(f)
            slots.append(slot)
            metas.append(meta)
        assert metas[0]["writer"]["pycauset"] == "builder page"
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", metas[0]["created"])
        assert metas[0]["drawn"] == "Drawn in the online causal set builder" and "drawn" not in metas[1]
        assert {k: v for k, v in metas[0].items() if k not in ignored} == \
            {k: v for k, v in metas[1].items() if k not in ignored}, case["name"]
        a, b = page.read_bytes(), engine.read_bytes()
        assert slots[0]["payload_length"] == slots[1]["payload_length"]
        end = 4096 + slots[0]["payload_length"]
        if "labels" in metas[0]:
            end = metas[0]["labels"]["offset"] + metas[0]["labels"]["length"]
        assert a[:16] == b[:16] and a[4096:end] == b[4096:end], case["name"]  # preamble, payload, sections
        loaded = pc.load(page, verify=True)
        if case["what"] == "matrix":
            np.testing.assert_array_equal(pc.to_numpy(loaded), pc.to_numpy(c.C))
        else:
            np.testing.assert_array_equal(pc.to_numpy(loaded.C), pc.to_numpy(c.C))
            assert list(loaded.labels) == list(c.labels)
            if case["points"]:
                np.testing.assert_array_equal(np.asarray(loaded.coordinates()), np.asarray(c.coordinates()))


@pytest.mark.skipif(_node_with_playwright() is None, reason="needs Node and Playwright (a headless browser)")
def test_the_page_opens_the_engines_pycauset_files(tmp_path):
    """Open .pycauset file: a causal matrix and causal sets saved by the engine come back as the
    same order (the page recomputes the light cones' order from the points: the engine's, bit for
    bit), with their labels; other files are refused, and a damaged one is caught."""
    import subprocess
    from pathlib import Path

    sprinkled = pc.spacetime.MinkowskiDiamond(2).sprinkle(120, seed=3)
    M = (np.random.default_rng(2).random((9, 9)) < 0.3)
    M = np.triu(M, 1)
    for _ in range(9):  # its transitive closure
        M = M | ((M.astype(int) @ M.astype(int)) > 0)
    perm = np.random.default_rng(4).permutation(9)
    relabelled = M[np.ix_(np.argsort(perm), np.argsort(perm))]  # the same order in labels perm
    C, labels = pc.natural_labelling(relabelled)
    with_labels = pc.causet(C, labels=labels)
    plain = pc.causet(M)
    one = pc.causet(np.zeros((1, 1), dtype=bool))
    cases = {
        "matrix": (sprinkled.C, "matrix", None),
        "points": (sprinkled, "set", "cone"),
        "labels": (with_labels, "set", "rel"),
        "plain": (plain, "set", "rel"),
        "one": (one, "set", "rel"),
        "four_d": (pc.spacetime.MinkowskiDiamond(4).sprinkle(10, seed=1), None, "2D causal diamond"),
        "dense": (pc.matrix(np.eye(3)), None, "the builder opens a causal matrix"),
    }
    paths = []
    for name, (obj, _, _) in cases.items():
        pc.save(obj, tmp_path / f"{name}.pycauset")
        paths.append(str(tmp_path / f"{name}.pycauset"))
    damaged = bytearray((tmp_path / "plain.pycauset").read_bytes())
    damaged[4096] ^= 1
    (tmp_path / "damaged.pycauset").write_bytes(bytes(damaged))
    paths.append(str(tmp_path / "damaged.pycauset"))
    (tmp_path / "paths.json").write_text(json.dumps(paths))
    tool = Path(__file__).resolve().parents[2] / "tools" / "check_builder.js"
    args = [_node_with_playwright(), str(tool), "--open", str(tmp_path / "paths.json"), str(tmp_path / "out.json")]
    r = subprocess.run(args, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    got = dict(zip([*cases, "damaged"], json.loads((tmp_path / "out.json").read_text())))
    for name, (obj, kind, mode) in cases.items():
        page = got[name]
        if kind is None:
            assert mode in page.get("error", ""), (name, page)
            continue
        assert "error" not in page, (name, page)
        assert page["kind"] == kind
        # The page shows the order in the file's numbering: its labels, else its indices.
        C = pc.to_numpy(obj if kind == "matrix" else obj.C).astype(bool)
        L = np.arange(C.shape[0]) if kind == "matrix" else np.asarray([int(v) for v in obj.labels])
        want = np.zeros_like(C)
        want[np.ix_(L, L)] = C
        np.testing.assert_array_equal(np.array(page["M"], dtype=bool), want, err_msg=name)
        assert sorted(page["labels"]) == list(range(C.shape[0]))
        if kind == "set":
            assert page["mode"] == mode
            if mode == "cone":
                np.testing.assert_array_equal(np.array(page["points"]), np.asarray(obj.coordinates()))
    assert "damaged" in got["damaged"]["error"]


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
        build_mod._Session(pc.spacetime.MinkowskiDiamond(2).sprinkle(501, seed=1))


@pytest.mark.parametrize("st", [pc.spacetime.KOrder(2), pc.spacetime.DeSitter(2), pc.spacetime.FLRW(2)],
                         ids=repr)
def test_a_2d_set_of_another_space_starts_from_its_order(st):
    # The page draws only the unit 2D diamond: other 2D points were sent as diamond points and
    # came back refused ("every point must lie inside the diamond") or as another order.
    c = st.sprinkle(15, seed=2)
    init = build_mod._initial(c)
    assert init["points"] is None
    np.testing.assert_array_equal(init["matrix"], pc.to_numpy(c.C).astype(int))
    back = build_mod._set_of({"mode": "rel", "matrix": init["matrix"]})
    np.testing.assert_array_equal(pc.to_numpy(back.C), pc.to_numpy(c.C))


def test_names_go_to_the_page_and_come_back():
    """A poset string's names reach the page as labels that are strings (it shows them on the
    points), and the names the page sends come back as the set's labels."""
    c = pc.causet("b < a, a < c, d = d")
    assert build_mod._initial(c)["labels"] == ["b", "a", "c", "d"]
    matrix = pc.to_numpy(c.C).astype(int).tolist()
    back = build_mod._set_of({"mode": "rel", "matrix": matrix, "labels": ["b", "a", "c", "d"]})
    assert back.labels.tolist() == ["b", "a", "c", "d"]
    np.testing.assert_array_equal(pc.to_numpy(back.C), pc.to_numpy(c.C))
    with pytest.raises(TypeError, match="CausalSet"):
        build_mod._Session(np.zeros((2, 2)))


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
    assert c.drawn == build_mod.DRAWN == "Drawn with pc.build()"
    # The files the page downloaded: the same set, and its causal matrix, with where they were drawn.
    saved = pc.load(saves / "causal_set.pycauset", verify=True)
    assert list(saved.labels) == [0, 1, 3, 2] and saved.drawn == build_mod.DRAWN
    assert pc.info(saves / "causal_matrix.pycauset")["drawn"] == build_mod.DRAWN
    np.testing.assert_array_equal(pc.to_numpy(saved.C), pc.to_numpy(c.C))
    np.testing.assert_array_equal(pc.to_numpy(pc.load(saves / "causal_matrix.pycauset", verify=True)), pc.to_numpy(c.C))
