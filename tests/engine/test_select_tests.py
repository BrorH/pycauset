"""tools/select_tests.py: the per-PR tier runs the tests a change's paths can affect."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("select_tests", ROOT / "tools" / "select_tests.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)


def test_documentation_runs_nothing():
    assert st.select(["documentation/docs/index.md", "benchmarks/db/x.json"])["linux"] == ""


def test_an_engine_change_runs_everything_on_linux_and_the_platform_tests_on_windows():
    r = st.select(["src/math/Compare.cpp"])
    assert r["linux"] == "all" and r["atlas"] == "true"
    assert "tests/engine/test_save_fidelity.py" in r["windows"].split()
    assert "tests/engine/test_compare.py" not in r["windows"].split()


def test_an_unknown_path_counts_as_an_engine_change():
    assert st.select(["somewhere/new.txt"])["linux"] == "all"


def test_a_test_file_runs_itself_and_the_smoke_files():
    r = st.select(["tests/engine/test_compare.py"])
    assert r["linux"].split() == sorted({"tests/engine/test_compare.py"} | st._tests(st.SMOKE))
    assert r["atlas"] == "false"


def test_causal_set_code_runs_its_area_only():
    r = st.select(["src/order/Edges.cpp"])
    tests = r["linux"].split()
    assert "tests/engine/test_order_edges.py" in tests and "tests/engine/test_compare.py" not in tests
    assert r["windows"] == r["linux"]


def test_a_tool_runs_the_tests_that_name_it():
    assert "tests/engine/test_select_tests.py" in st.select(["tools/select_tests.py"])["linux"].split()
