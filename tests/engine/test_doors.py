"""The compiler's list of ways around the shared layers (tools/check_doors.py; LAYER_ENFORCEMENT.md §2.6): what
it holds a change to. That the compiler reports each kind of door is tried by the check itself on every run
(tools/doors_planted.cpp), on the job that has the sources configured."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_doors  # noqa: E402
import check_layers  # noqa: E402
import check_pr_rules  # noqa: E402

A, B = "src/math/A.cpp", "src/math/B.cpp"
ROWS = {(A, "sum", "element", "get"): (2, "waits: a step"), (A, "sum", "loop", "ParallelFor"): (1, "stays: a reason"),
        (A, "norm", "element", "get"): (1, "held: a count")}


def counted(rows):
    return {k: n for k, (n, _) in rows.items()}


def test_the_committed_list_reads_back_and_every_row_says_what_becomes_of_it():
    text = check_doors.LIST.read_text(encoding="utf-8")
    rows = check_doors.parse(text)
    assert check_doors.write(rows) == text
    assert not check_doors.differences(counted(rows), rows)
    assert not check_doors.by_hand_errors()
    assert not check_doors.grant_errors(counted(rows))


@pytest.mark.parametrize("key, n, said", [
    ((B, "mean", "element", "get"), 1, "the list has 0"),          # a new file
    ((A, "norm", "raw_write", "data"), 1, "the list has 0"),       # a new kind in a listed function
    ((A, "sum", "element", "get"), 3, "in 3 place(s), the list has 2"),
    ((A, "sum", "element", "get"), 1, "lower the list"),
    ((A, "sum", "element", "get"), 0, "lower the list"),
])
def test_a_use_that_is_not_listed_fails_and_so_does_a_row_without_its_uses(key, n, said):
    now = {k: v for k, v in {**counted(ROWS), key: n}.items() if v}
    found = check_doors.differences(now, ROWS)
    assert len(found) == 1 and said in found[0]


@pytest.mark.parametrize("status", ["", "later", "waits:", "fine: it is"])
def test_a_row_without_a_status_fails(status):
    rows = {**ROWS, (B, "f", "loop", "ParallelFor"): (1, status)}
    assert len(check_doors.differences(counted(rows), rows)) == 1


def test_what_waits_is_counted_by_place():
    assert check_doors.waiting(ROWS) == 2
    assert check_doors.waiting({(A, "f", "element", "get"): (5, "waits 2: a step")}) == 2


def test_windows_only_asks_for_more_than_the_list_has():
    fewer = {k: n for k, n in counted(ROWS).items() if k[1] != "norm"}
    assert not check_doors.more_than_listed(fewer, ROWS)
    more = {**counted(ROWS), (A, "windows_only", "element", "get"): 1}
    assert len(check_doors.more_than_listed(more, ROWS)) == 1


def rises(old, new):
    was = check_doors.per_file(check_doors.follow_moves(old, new), "element")
    now = check_doors.per_file(new, "element")
    return sorted(k for k, n in now.items() if n > was.get(k, 0))


def test_a_use_moves_within_its_file_and_a_whole_function_between_files():
    renamed = {**ROWS, (A, "total", "element", "get"): ROWS[A, "sum", "element", "get"]}
    del renamed[A, "sum", "element", "get"]
    assert not rises(ROWS, renamed)
    moved = {(B if fn == "sum" else file, fn, kind, door): v for (file, fn, kind, door), v in ROWS.items()}
    assert not rises(ROWS, moved)


def test_a_new_use_does_not_hide_behind_one_that_went():
    gone = {k: v for k, v in ROWS.items() if k[1] != "norm"}
    assert rises(ROWS, {**gone, (B, "mean", "element", "get"): (1, "stays: x")}) == [f"{B}: get"]  # another function
    copied = {**ROWS, (B, "norm", "element", "get"): (1, "stays: x")}
    assert rises(ROWS, copied) == [f"{B}: get"]  # the first is still there
    grown = {**gone, (B, "norm", "element", "get"): (2, "stays: x")}
    assert rises(ROWS, grown) == [f"{B}: get"]  # it moved and grew


def test_a_mark_taken_off_a_door_that_is_still_used_is_an_exception():
    head = "PYCAUSET_DOOR(element) double get(int i) const;\n"
    use = {"src/math/A.cpp": "double f(const M& m) { return m.get(0); }\n"}
    old = {"include/pycauset/M.hpp": head, **use}
    removed = check_pr_rules.marks_removed
    assert not removed(old, old)
    assert removed(old, {**old, "include/pycauset/M.hpp": "double get(int i) const;\n"})
    assert removed(old, {**old, "include/pycauset/M.hpp": "double get(long i) const;\n"})
    assert not removed(old, {"include/pycauset/N.hpp": head, **use})  # its header was renamed
    assert not removed(old, {"include/pycauset/M.hpp": "", "src/math/A.cpp": ""})  # the door is gone with its uses


def test_the_layers_count_the_list():
    text = check_doors.LIST.read_text(encoding="utf-8")
    assert check_layers.total(text, "tools/doors.json", "element") == sum(
        n for (_, _, kind, _), (n, _) in check_doors.parse(text).items() if kind == "element")
    assert check_layers.total(text, "tools/doors.json", "no_such_kind") is None


@pytest.mark.parametrize("declared, name", [
    ("double pycauset::MatrixBase::get_element_as_double(uint64_t, uint64_t) const", "get_element_as_double"),
    ("T* pycauset::DenseMatrix<T>::data(pycauset::key::Raw) [with T = std::complex<double>]", "data"),
    ("void pycauset::ParallelFor(size_t, size_t, Func) [with Func = f(X<Y<int> >)::<lambda(size_t)>; size_t = long]",
     "ParallelFor"),
    ("pycauset::values::Reader<std::complex<float> >", "Reader"),
])
def test_the_name_in_a_compiler_message(declared, name):
    assert check_doors.door_name(declared) == name


@pytest.mark.parametrize("declared, line, kept", [
    ("pycauset::DenseMatrix<T>::get", "x = m.get(i, j);", 7),
    ("pycauset::values::Reader<double>", "values::Reader<double> r(a);", 0),       # the class, once a line
    ("pycauset::values::Reader<double>::Reader", "values::Reader<double> r(a);", None),
    ("pycauset::values::Reader<double>::tiles", "if (r.tiles()) return;", None),   # g++ marks no member
    ("all_finite", "PYCAUSET_DOOR(check) auto all_finite = [&]() {", None),        # its own declaration
])
def test_what_msvc_reports_is_read_as_gcc_would_say_it(tmp_path, monkeypatch, declared, line, kept):
    monkeypatch.setattr(check_doors, "ROOT", tmp_path)
    (tmp_path / "a.cpp").write_text(line + "\n")
    door = check_doors.door_name(declared)
    use = check_doors.as_gcc(("a.cpp", 1, 7, "reader", door), declared, frozenset({"Reader"}))
    assert use == (None if kept is None else ("a.cpp", 1, kept, "reader", door))


def test_the_marked_classes_are_found():
    assert {"Reader", "BlockMatrix", "Destination"} <= check_doors.marked_classes()


def test_another_compiler_is_refused(tmp_path, monkeypatch):
    # The list is one compiler's: g++ 15 reported 12 rows lower, which reads as uses that are gone.
    (tmp_path / "compile_commands.json").write_text(json.dumps(
        [{"directory": str(tmp_path), "file": "a.cpp", "command": "g++ -o a.o -c a.cpp"}]))
    for version, refused in (("13.3.0", False), ("15.2.0", True), ("", True)):
        monkeypatch.setattr(check_doors.subprocess, "run",
                            lambda *a, v=version, **k: check_doors.subprocess.CompletedProcess(a, 0, stdout=v + "\n"))
        assert bool(check_doors.other_compiler(tmp_path)) is refused, version


_LIST = check_doors.write({("src/a.cpp", "f", "element", "get"): (3, "waits: step 4"),
                           ("src/a.cpp", "g", "element", "get"): (2, "stays: one value is asked for")})
_HAND = ("file\tfunction\tlayer\twhat\tcount\tstatus\n"
         "src/a.cpp\tf\tvalues\ta loop\t2\twaits: step 4\n"
         "src/a.cpp\tg\tvalues\ta sum\t1\tunsorted: not read yet\n")


@pytest.mark.parametrize(("which", "old", "new", "caught"), [
    (0, "waits: step 4", "stays: it is fine", True),
    (0, "waits: step 4", "held: counted", True),
    (0, "waits: step 4", "waits 1: step 4", True),  # two of the three places called settled
    (0, "waits: step 4", "waits: step 5", False),
    (0, "stays: one value", "waits: step 4; one value", False),
    (0, ' "src/a.cpp | f | get | waits: step 4": 3,', "", False),  # its uses are gone
    (0, '"element": {', '"element": {"src/b.cpp | h | get | stays: new": 1,', True),
    (0, "src/a.cpp | g |", "src/a.cpp | h |", False),  # moved within its file
    (1, "waits: step 4", "stays: it is fine", True),
    (1, "unsorted: not read yet", "stays: it is fine", True),
    (1, "unsorted: not read yet", "waits: step 4", False),
    (1, "src/a.cpp\tg\tvalues\ta sum\t1\tunsorted: not read yet\n", "", False),
])
def test_work_that_is_called_settled_instead_of_done_is_an_exception(which, old, new, caught):
    texts = [_LIST, _HAND]
    assert old in texts[which]
    changed = texts.copy()
    changed[which] = texts[which].replace(old, new, 1)
    assert not check_pr_rules.called_settled(texts, texts)
    assert bool(check_pr_rules.called_settled(texts, changed)) is caught
    assert not check_pr_rules.called_settled([None, None], changed)  # (the PR that adds the lists)
