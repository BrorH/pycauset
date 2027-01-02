"""Room is conserved (LAYER_ENFORCEMENT.md §4.10; documentation/dev/design/MEMORY_PLAN.md §3.1).

The figures chain of the record (catalogue 521, 607, 615, 638, 660, 688, 723, 831: a dozen PRs,
each fixing one term of "what is free") broke one of three invariants. These tests hold all of them
against the operating system's real figures, on Linux and Windows runners both:

- holding a value of B bytes lowers the room by B once, whether it is RAM storage, a claim that
  then allocates, or a mapped file's pages brought in;
- what a holder gives back comes back: a deleted value, a closed claim, a finished call;
- every figure of room moves with the same ledger (no figure counts a term another leaves out).

No override of the OS's figures: an override fixes the available figure, which is what moves when
memory is taken, so it cannot test conservation. Each test runs in a child process (its private
memory PyCauset's own, under the sanitizers too: _own_memory.py) and measures a few times, since
other processes on the runner move the machine's figures too: a test passes when one of its
attempts is within the slack.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

from tests.engine._own_memory import own_memory_env

PRELUDE = textwrap.dedent(
    """
    import gc, sys, time
    import numpy as np
    import pycauset as pc
    from tests.conftest import pinned_room
    native = pc._native
    MIB = 1 << 20
    B = 160 * MIB          # past the pool's largest kept block (half its 256 MiB limit)
    SLACK = 24 * MIB

    # Other processes move the machine's free figure (four test shards on one runner: 32 MB between
    # two readings). What they take or give back is the free figure's change that this process's
    # own memory (private and mapped file pages) does not explain: taken off each figure the
    # machine's bound decides, so a test sees PyCauset's own ledger only. Under set_memory_limit the
    # bound is the process's own and needs nothing taken off.
    BASE = {"room": "commit_room", "machine_room": "commit_room", "room_for_files": "available",
            "room_for_held": "available", "room_giving_back_files": "available"}
    _ref = {}

    def figures():
        gc.collect()
        time.sleep(0.08)   # past the governor's kept readings (20 and 50 ms)
        f = dict(native._budget_figures())
        r = native._memory_pressure()  # (the same reading: kept for 50 ms)
        own = r["process_private"] + r["process_file_resident"]
        if pc.get_memory_limit() in (None, 0):
            for k, base in BASE.items():
                others = r[base] + own  # constant while only this process moves
                _ref.setdefault(base, others)
                f[k] += _ref[base] - others
        return f

    def attempts(body, n=10):
        # (A few attempts still: the correction above is exact only for memory the OS counts at
        # once; another process's page cache settling can lag a reading.)
        last = None
        for i in range(n):
            ok, last = body()
            if ok:
                return
            time.sleep(0.2 * i)
        raise AssertionError(last)

    def held_ram(nbytes):
        # A RAM matrix of `nbytes`, every page written (the OS counts a page once it is touched).
        n = int((nbytes // 8) ** 0.5)
        m = pc.zeros((n, n), dtype=pc.float64)
        m.fill(1.0)
        assert m.backing_file in ("", ":memory:"), m.backing_file
        return m, n * n * 8
    """
)


def _child(body: str, timeout: float = 240) -> None:
    code = PRELUDE + textwrap.dedent(body)
    r = subprocess.run([sys.executable, "-c", code], env=own_memory_env(), capture_output=True, text=True,
                       timeout=timeout)
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no process reading")
@pytest.mark.parametrize("limit", [False, True], ids=["machine", "memory_limit"])
def test_ram_storage_lowers_the_room_once_and_gives_it_back(limit):
    # The plainest case: B bytes of RAM storage, written, cost B of room, under the machine's bound
    # and under set_memory_limit; deleted, they come back.
    _child(
        f"""
        if {limit}:
            pc.set_memory_limit(native._memory_pressure()["process_private"] + 2048 * MIB)
        def body():
            r0 = figures()["room"]
            m, nb = held_ram(B)
            r1 = figures()["room"]
            del m
            r2 = figures()["room"]
            took, back = r0 - r1, r2 - r1
            return abs(took - nb) <= SLACK and abs(back - nb) <= SLACK, dict(took=took, back=back, bytes=nb)
        attempts(body)
        """
    )


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no process reading")
@pytest.mark.parametrize("limit", [False, True], ids=["machine", "memory_limit"])
def test_a_claim_and_what_it_allocates_lower_the_room_once(limit):
    # A call claims its working memory, then allocates it: the room falls by the claim once, not
    # again when the claimed memory is taken from the system (607 / PR 649 fixed this under the
    # limit only; the machine's bound counted the claim and the allocation both).
    _child(
        f"""
        if {limit}:
            pc.set_memory_limit(native._memory_pressure()["process_private"] + 2048 * MIB)
        def body():
            r0 = figures()["room"]
            c = native._budget_claim_open(B, B)
            r1 = figures()["room"]
            m, nb = held_ram(B)    # the claim's memory, now allocated
            r2 = figures()["room"]
            del m
            native._budget_claim_close(c)
            r3 = figures()["room"]
            claim, alloc, back = r0 - r1, r1 - r2, r3 - r0
            ok = abs(claim - B) <= SLACK and abs(alloc) <= SLACK and abs(back) <= SLACK
            return ok, dict(claim=claim, then_allocated=alloc, after=back)
        attempts(body)
        """
    )


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no process reading")
@pytest.mark.xfail(strict=False, reason="the pool's kept blocks are private memory, room only once a refusal "
                   "gives them back (give_back, 660's fix); room by the account's rule with §4.10's owned buffers")
def test_freed_storage_the_pool_keeps_is_room():
    # A freed result the pool keeps for reuse is PyCauset's to hand out again: it is room, at once,
    # not only once a refusal gives it back (660: a call straight after a pooled result was freed
    # was refused, "about 0 MB are free", and ran 0.03-0.5 s later).
    _child(
        """
        def body():
            r0 = figures()["room"]
            m, nb = held_ram(64 * MIB)   # a pooled size
            r1 = figures()["room"]
            del m
            f = figures()
            back = f["room"] - r1
            return f["pool_held"] >= nb and abs(back - nb) <= SLACK, dict(back=back, bytes=nb, pool_held=f["pool_held"])
        attempts(body)
        """
    )


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no process reading")
def test_a_finished_call_gives_back_what_it_took():
    # A product's working memory and result, all freed: the room is where it was.
    _child(
        """
        pc.set_memory_limit(native._memory_pressure()["process_private"] + 2048 * MIB)  # (the process's own figure)
        a = pc.zeros((1500, 1500), dtype=pc.float64); a.fill(1.0)
        b = pc.zeros((1500, 1500), dtype=pc.float64); b.fill(2.0)
        (a @ b).fill(0.0)  # (warm: the pool's blocks and the BLAS threads' stacks exist)
        def body():
            r0 = figures()["room"]
            r = a @ b
            float(r[0, 0])
            del r
            r1 = figures()["room"]
            return abs(r1 - r0) <= SLACK, dict(before=r0, after=r1)
        attempts(body)
        """
    )


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no process reading")
def test_every_figure_moves_with_the_same_ledger():
    # Private storage of B bytes lowers every figure that bounds PyCauset's own memory by B: the
    # room, the machine's room, the files' room and the held memory's room (a figure that left a
    # term out was the chain's usual form: 521, 638, 660, each fixed for one figure).
    _child(
        """
        names = ["room", "machine_room", "room_for_files", "room_for_held"]
        def body():
            f0 = figures()
            m, nb = held_ram(B)
            f1 = figures()
            drops = {k: f0[k] - f1[k] for k in names}
            del m
            return all(abs(d - nb) <= SLACK for d in drops.values()), dict(drops, bytes=nb)
        attempts(body)
        """
    )


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no process reading")
def test_a_deleted_file_backed_value_gives_its_pages_back():
    # A file-backed value's pages in memory cost room (615, 638: once, not twice); deleted, they
    # come back once its mapping is closed (660: a call straight after `del` of a large file-backed
    # result was refused, "about 0 MB are free", and ran 0.03-0.5 s later).
    _child(
        """
        margin = native._get_ram_safety_margin()
        def body():
            native._set_ram_safety_margin(1 << 62)
            prev = native._set_thread_placement(0)
            m = pc.zeros((4096, 4096), dtype=pc.float64)  # 128 MB, a file
            native._set_thread_placement(prev)
            native._set_ram_safety_margin(margin)
            assert m.backing_file not in ("", ":memory:"), m.backing_file
            m.fill(1.5)
            float(pc.sum(m))  # (its pages in through the mapping)
            f0 = figures(); p0 = native._memory_pressure()["process_file_resident"]
            del m
            f1 = figures(); p1 = native._memory_pressure()["process_file_resident"]
            pages = p0 - p1   # the file's pages that were in memory
            back = f1["room"] - f0["room"]
            return pages >= 64 * MIB and abs(back - pages) <= SLACK, dict(back=back, pages=pages)
        attempts(body)
        """
    )


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux: a release shows in the process's file pages")
def test_a_pass_never_releases_what_a_running_calls_plan_holds():
    # The third invariant of §4.10: nothing acts on a call's memory but its plan. A write-behind
    # pass releases a file's pages from the process (the control); while a call's plan holds the
    # file resident it writes them and leaves them in place (324: a pass paged out the operands a
    # dgemm was reading, 236 s against 17; four such chains in the record, one a freeze).
    _child(
        """
        margin = native._get_ram_safety_margin()
        native._set_ram_safety_margin(1 << 62)
        prev = native._set_thread_placement(0)
        m = pc.zeros((4096, 4096), dtype=pc.float64)  # 128 MB, a file
        native._set_thread_placement(prev)
        native._set_ram_safety_margin(margin)
        assert m.backing_file not in ("", ":memory:"), m.backing_file
        native._set_explicit_writes(0)  # (written through the mapping: its pages in the process)
        # Only the probe's own pass acts, in a room where the plan holds the file: when the machine ran
        # short (four sanitized test processes on one runner) the background passes had released
        # most of the file before the probe's first reading, and the control had 36 MB left to release.
        native._set_io_hints(False, True, True)
        def run(hold):
            m.fill(2.5 if hold else 1.5)
            float(pc.sum(m))
            return native._plan_hold_probe(m, hold)
        with pinned_room(1024 * MIB):
            free = run(False)
            held = run(True)
        assert free["before"] - free["after"] >= 96 * MIB, free   # the control: released
        assert held["residency"] == "resident", held
        assert held["before"] - held["after"] <= SLACK, held       # held: left in place
        assert held["spared"] >= 96 * MIB, held
        """
    )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows: only there does a view keep a resident part")
def test_giving_back_the_resident_parts_spares_what_a_running_calls_plan_holds():
    # The held step of give_back (a claim or a plan about to refuse, inside a call) releases the
    # write-behind's resident parts from the working set (831's fix). A part a running call's plan
    # holds resident stays: the call reads it, and released it came back page by page.
    _child(
        """
        native._set_explicit_writes(0)
        native._set_io_hints(False, True, True)  # (no passes: only the release acts)
        def run(hold):
            prev = native._set_thread_placement(0)
            m = pc.zeros((4096, 4096), dtype=pc.float64)  # 128 MB, a file
            native._set_thread_placement(prev)
            assert m.backing_file not in ("", ":memory:"), m.backing_file
            m.fill(2.5 if hold else 1.5)
            float(pc.sum(m))
            # (The part set for the test: a runner's room or pressure can leave a new view none.)
            return native._plan_hold_probe(m, hold, "release_resident", 1 << 40), m  # (the whole view)
        free, a = run(False)
        assert free["kept"] >= 32 * MIB, free                       # a resident part to release
        assert free["before"] - free["after"] >= free["kept"] - SLACK, free   # the control: released
        held, b = run(True)
        assert held["residency"] == "resident", held
        assert held["kept"] >= 32 * MIB, held
        assert held["before"] - held["after"] <= SLACK, held       # held: left in the working set
        assert held["spared"] >= held["kept"] - SLACK, held
        """
    )


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS: no process reading")
def test_a_plan_takes_the_memory_held_by_choice():
    # Windows gives a newly mapped file a resident part (the write-behind's, held in the ledger and
    # owed while its pages are not in memory): an inverse of a loaded 23 GB file on a 32 GB PC was
    # planned in 5.3 GB of 21.3, the load's view holding 16 GB. A plan decides by the room with what
    # is held by choice given back (room_giving_back_held), and gives it back when its pick needs it.
    # Here a slabbed inverse keeps its factor and result in memory (2 matrices) only with A's part
    # given back: decided at room() alone (the preview at that room, as before) X is streamed.
    _child(
        """
        # The limit set below is the only bound: the machine's own figure is pinned far above it. (On a
        # runner short of memory, four sanitized test processes on it, X was rightly streamed.)
        native._set_available_override(64 << 30)
        native._set_pressure_override(0)
        native._set_slab_bytes(2 << 20)
        n = 2048
        N = n * n * 8
        rng = np.random.default_rng(0)
        a = pc.matrix(rng.standard_normal((n, n)) + n ** 0.5 * np.eye(n), storage="disk")
        w = pc.matrix(rng.standard_normal((n, n)) + n ** 0.5 * np.eye(n), storage="disk")
        pc.inv(w)  # (warm: the BLAS threads' buffers are in the process's memory before the limit is set)
        del w
        gc.collect()
        # The limit midway between what the slabs in memory need with A's part held (3 matrices) and
        # given back (2): at 2.2 matrices, 2 MB the process took after the limit was set (Python's own,
        # say) streamed X.
        pc.set_memory_limit(native._memory_pressure()["process_private"] + int(2.5 * N))
        # (a's own pages on the disk first: still unwritten on a slow runner, they are owed too, one
        # matrix less room than the figures below. Windows, run 53202247698.)
        native._write_behind_flush_now()
        native._write_behind_set_keep(a, N)   # (as Windows' resident share of a new view)
        f = native._budget_figures()
        assert f["held_resident"] >= N - MIB, f
        assert f["room"] < 1.6 * N and f["room_giving_back_held"] > 2.4 * N, f
        d = native._plan_preview(lambda: pc.inv(a), f["room"])
        assert "result 34 MB streamed" in d["text"], d["text"]
        x = pc.inv(a)
        assert x.backing_file in ("", ":memory:"), (x.backing_file, f, native._budget_figures())
        assert np.abs(np.asarray(x) @ np.asarray(a) - np.eye(n)).max() < 1e-10
        """
    )
