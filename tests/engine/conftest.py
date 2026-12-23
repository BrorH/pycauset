"""Engine tests run with an isolated spill directory and from an isolated cwd."""
from __future__ import annotations

import warnings

import pycauset as pc

import pytest

from tests.conftest import pinned_room


@pytest.fixture(autouse=True, scope="session")
def _isolated_storage(tmp_path_factory):
    root = tmp_path_factory.mktemp("pycauset_storage")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PyCausetStorageWarning)
        pc.set_backing_dir(root)
    yield root


@pytest.fixture(autouse=True)
def _order_room(request):
    """The order layer's tests run with a pinned room of 1 GiB (tests/conftest.py's pinned_room).
    Its planner builds a causal set's bits when they fit a share of the room
    (build_for_rows_on_demand, Plan::derived_fits), so a test that asserts a planned build or a route
    read the machine's free memory: four ASan shards and their quarantine left too little, and
    `assert not c.C._pending` failed (the sprinkle and the 4d planner tests). The bits of these
    tests take a few MB."""
    if not request.module.__name__.rsplit(".", 1)[-1].startswith("test_order_"):
        yield
        return
    with pinned_room(1 << 30):
        yield


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """Anything written relative to the cwd lands in a per-test temp dir."""
    monkeypatch.chdir(tmp_path)
    yield tmp_path
