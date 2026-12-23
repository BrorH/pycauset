"""What a file says about itself (pc.info): the writer record with the machine and the settings
at the save, the local time with its offset, the user's attrs, and where a causal set was drawn
(`CausalSet.drawn`), which travels with the set and can be removed."""
import copy
import pickle
import re

import pycauset as pc
from pycauset._internal.api import build as build_mod
from pycauset._internal.context import native as _native

import numpy as np
import pytest


def _drawn_set():
    """A set as pc.build returns it for a set drawn in the page."""
    got = build_mod._set_of({"mode": "rel", "matrix": [[0, 1, 1], [0, 0, 1], [0, 0, 0]]})
    got._drawn = build_mod.DRAWN
    return got


def test_the_writer_record_has_the_machine_and_the_settings_at_the_save(tmp_path):
    p = tmp_path / "m.pycauset"
    pc.save(pc.matrix(np.eye(3)), p)
    info = pc.info(p)
    w = info["writer"]
    assert w["cores"] >= 1 and w["ram"] > 0 and w["threads"] == pc.get_num_threads()
    assert w["memory_limit"] == 0 and w["lazy"] is bool(_native._get_lazy())  # (PYCAUSET_LAZY=0 runs too)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", info["created"])
    # The settings are read at each save, not once per process.
    before = pc.get_memory_limit()
    pc.set_memory_limit(1 << 30)
    try:
        pc.save(pc.matrix(np.eye(3)), p)
        assert pc.info(p)["writer"]["memory_limit"] == 1 << 30
    finally:
        pc.set_memory_limit(before)
    # Nothing that names the person or the machine.
    import getpass
    import platform

    text = repr(info)
    assert getpass.getuser() not in text.split("'platform'")[0] and platform.node() not in text
    assert str(tmp_path) not in text


def test_a_drawn_set_keeps_its_note_through_save_load_copies_and_pickles(tmp_path):
    c = _drawn_set()
    assert c.drawn == "Drawn with pc.build()"
    p, q = tmp_path / "a.pycauset", tmp_path / "b.pycauset"
    pc.save(c, p, attrs={"drawn": "mine", "note": "x"})
    info = pc.info(p)
    assert info["drawn"] == "Drawn with pc.build()" and info["attrs"] == {"drawn": "mine", "note": "x"}
    loaded = pc.load(p)
    assert loaded.drawn == c.drawn
    pc.save(loaded, q)  # saved again: still drawn
    assert pc.info(q)["drawn"] == c.drawn and pc.load(q).drawn == c.drawn
    for other in (copy.copy(loaded), copy.deepcopy(loaded), pickle.loads(pickle.dumps(loaded)), copy.deepcopy(c)):
        assert other.drawn == c.drawn
    # An ordinary set has none.
    plain = tmp_path / "plain.pycauset"
    pc.save(pc.spacetime.MinkowskiDiamond(2).sprinkle(10, seed=1), plain)
    assert pc.info(plain)["drawn"] is None and pc.load(plain).drawn is None


def test_the_drawn_note_is_removed_in_one_step(tmp_path):
    c = _drawn_set()
    c.drawn = None
    p = tmp_path / "a.pycauset"
    pc.save(c, p)
    assert pc.info(p)["drawn"] is None and pc.load(p).drawn is None
    with pytest.raises(TypeError, match="drawn"):
        c.drawn = 3


def test_a_set_sent_back_unchanged_keeps_its_own_note(tmp_path):
    """pc.build(c) answered with c as it came: not drawn there (its own note, or none); changed
    in the page: drawn there."""
    import json
    import threading
    import urllib.request

    def send(start, matrix):
        s = build_mod._Session(start)
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("r", s.wait()), daemon=True)
        t.start()
        body = json.dumps({"token": s.token, "action": "send", "mode": "rel", "matrix": matrix}).encode()
        urllib.request.urlopen(urllib.request.Request(s.url + "submit", data=body), timeout=10).read()
        t.join(10)
        return out["r"]

    chain = [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
    plain = pc.causet(chain)
    assert send(plain, chain).drawn is None
    assert send(plain, [[0, 1, 0], [0, 0, 0], [0, 0, 0]]).drawn == build_mod.DRAWN
    noted = pc.causet(chain)
    noted.drawn = "Drawn in the online causal set builder"
    assert send(noted, chain).drawn == "Drawn in the online causal set builder"
    assert send(None, chain).drawn == build_mod.DRAWN
