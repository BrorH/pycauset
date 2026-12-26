"""Residency: what PyCauset's choice of RAM or file costs (the memory audit, 2026-12-18).

    python benchmarks/residency.py                       # every case but matmul_ooc
    python benchmarks/residency.py --cases placement lazy
    python benchmarks/residency.py --cases matmul_ooc    # A @ B past a 3 GB limit (minutes)

Each measurement runs in a fresh process (optionally inside a memory cgroup of its own, as
benchmarks/massive.py makes them, which needs root) and records: wall time (the benchmark's
stats), and in `extra_info` the peak growth of the resident set, the bytes the process wrote
and read (`/proc/self/io` write_bytes / read_bytes: pages dirtied for a file and pages read from
the disk), the device's own sectors written and read during the call (machine-wide), the
temporary files alive at the peak and the write-behind's passes. Linux only.

Cases (documentation/dev/design/RESIDENCY_AUDIT.md; bug catalog entries 520-527):
- `placement`: element-wise results of 1.1 GB (n = 12,000 float64) with the memory free, sent to
  files by a placement request (files above 1 MiB; until memory plan step 2 the default 1 GiB
  threshold did this) and placed by the memory budget (RAM, the default);
- `writebehind`: `A @ B` at n = 16,000 (three 1.95 GB matrices) inside a 12 GB limit: files (by
  request) with the write-behind on, files with it off, RAM (the budget's choice);
- `matmul_ooc`: the same product inside a 3 GB limit;
- `causal_axis`: row sums of a sprinkled 2D set (n = 150,000) by `sum(axis=1)` and by `C @ ones`;
- `lazy`: lazy results consumed whole at n = 8,000 (`(A+B) @ v`, `sum(A*B)`, `trace(A@B)`,
  `A+B+A`, a column window @ v; `A @ v` for scale);
- `load_npy`: importing a 1.95 GB `.npy` (copied, and mapped with `mmap_mode="c"`) against
  opening the same matrix as `.pycauset`;
- `iadd`: `A += 1.0` at n = 8,000.
Round 2 (entries 527-539): every case on a file-backed 1.95 GB matrix (n = 16,000, opened from
`.pycauset`) runs with the memory free and inside a 1 GiB limit (the file does not fit: the
read bytes over 1.95 GB are the passes):
- `reduce`: whole and axis reductions (`sum`, `max` (no axis: it has none), `norm`, `sum(A.T, axis=0)`), and axis
  reductions of a sprinkled causal set (n = 150,000);
- `chain`: lazy chains at n = 8,000 in RAM (`(A@B)@v`, `A@B@A@v`, `matrix_power(A, 3)@v`,
  `eigvals_arnoldi(2*(A+B), 4)`);
- `linalg`: `solve`, `det`, `slogdet`, `lu`, `qr` at n = 12,000 (1.15 GB: files by request, and
  the budget's choice), and `eigvalsh(S, k=4)` of a file-backed symmetric n = 16,000
  (1.02 GB packed; also in 512 MB);
- `past_ram_pair`, `past_ram_pair_46k` (not default): `trace(A @ B)` of two 9.25 GB files (18.5 GB
  together on a 15 GB machine) and of two 17 GB ones (memory plan step 7);
- `io`: `save` of a lazy sum and of a file-backed matrix, `save_npy`, `convert_file`,
  `load_npz`, `pickle`;
- `past_ram_io`, `past_ram_npy`: save and save_npy, then load_npy and convert_file, of a 17 GB
  matrix on a 15 GB machine;
- `grid_product` (not default): `G @ G` of a 2 x 2 grid of windows of a 7.2 GB file, and `A @ A` of it;
- `inplace_ram`, `past_ram_inplace`: `A += x` at n = 8,000 and of a 17 GB computed matrix (memory
  plan step 9).
- `save_product`: `save(X @ Y)` of a lazy product (64-wide operands) at n = 12,000 and of a 17 GB
  one, and the saved product read after (catalog 530).
Round 3 (entries 538-546): `retest`, `hunt`; `past_ram`, a random 17 GB float64 matrix
(n = 46,000, `.pycauset`) past the machine's RAM without a cgroup; `past_ram_linalg`, top-k
eigenvalues of its 8.5 GB symmetric A + A.T and a product at n = 30,000 (7.2 GB operands).
`--balloon G` holds G GiB of written anonymous memory in another process for the whole run (no
swap: it cannot be paged out), so the pressure is the whole machine's, as a user's would be;
`scorecard`: the week's finish line (documentation/dev/FINISH_R2_WEEK.md), rows 1-12 in one
group, past the RAM where the row is about files (names start with the row's number).
`eig_width` (not default): row 5's eigvalsh with 8- and 16-wide blocks (528's passes).
`hunt4_fixes` (not default): `(A - A.T) @ v`, `(2 * A) @ v` and `save(A[:, :N/2])` of the 17 GB file
(catalog 552, 501, 553), with `A @ v` for one pass.
`--python` measures another build (an older commit's worktree) on the same files.
(The first recorded run also had a `pressure` case: a 256 MB object's placement while another
process read a file in a 256 MB cgroup. It saw no pressure, so it was dropped.)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import benchdb  # noqa: E402

GiB = 1 << 30

CHILD = r'''
import os, sys, time, threading, json
sys.path.insert(0, {python!r})
import numpy as np, pycauset as pc
rng = np.random.default_rng(0)
{counters}_peak_files = [0]
_stop = False
def _watch():
    while not _stop:
        _peak_files[0] = max(_peak_files[0], len(pc._native._live_temp_files()))
        time.sleep(0.02)
{setup}
rss0 = _start()
pc._native._reset_write_behind_stats()
try:  # (the memory account's check: the worst governing plan of the code, claimed against measured)
    pc._native._plan_account(True, True)
except Exception:
    pass
try:  # (the I/O ledger: what the engine asked for, explicit and through mappings, against the device)
    _ledger_slot = pc._native._io_ledger_start()
except Exception:
    _ledger_slot = None
d0 = _dev(); io0 = _io()
th = threading.Thread(target=_watch, daemon=True); th.start()
try:  # (the kernel log: which read and write routes the call took, "io.explicit", "io.mapped: <why>")
    pc._native._debug_kernel_log_start()
except Exception:
    pass
t0 = time.perf_counter()
{code}
t = time.perf_counter() - t0
_stop = True; th.join()
io1 = _io(); d1 = _dev()
try:
    _log = pc._native._debug_kernel_log_stop()
    _routes = {{}}
    for _k in _log:
        if _k.startswith("io."):
            _routes[_k] = _routes.get(_k, 0) + 1
except Exception:
    _routes = None
try:
    _account = pc._native._plan_account(True)
except Exception:
    _account = None
_ledger = None
if _ledger_slot is not None:
    try:
        _e = pc._native._io_ledger_stop(_ledger_slot)
        _ledger = {{k: sum(x.get(k, 0) for x in _e) for k in ("read", "written", "mapped_read", "mapped_written")}}
        _ledger["routes"] = sorted({{x["route"] for x in _e if x.get("route")}})
    except Exception:
        _ledger = None
print("RESULT " + json.dumps(dict(
    seconds=t, peak_growth_bytes=_peak() - rss0, peak_bytes=_peak(),
    written_bytes=io1["write_bytes"] - io0["write_bytes"], read_bytes=io1["read_bytes"] - io0["read_bytes"],
    device_written_bytes=d1[0] - d0[0], device_read_bytes=d1[1] - d0[1],
    temp_files_peak=_peak_files[0], write_behind_passes=pc._native._write_behind_passes(),
    pressure=pc._native._memory_pressure()["level"], io_routes=_routes, account=_account, ledger=_ledger,
    extra=globals().get("EXTRA"))))
'''

# The child's counters. Linux: /proc (the process's read / written bytes, its resident peak reset
# at the start, the block devices' sectors).
LINUX_COUNTERS = r'''
def _io():
    d = {}
    for line in open("/proc/self/io"):
        k, v = line.split(":"); d[k] = int(v)
    return d
def _status(key):
    for line in open("/proc/self/status"):
        if line.startswith(key): return int(line.split()[1]) * 1024
_disks = [d for d in os.listdir("/sys/block") if not d.startswith(("loop", "ram", "zram", "dm-"))]
def _dev():
    w = r = 0
    for line in open("/proc/diskstats"):
        p = line.split()
        if p[2] in _disks:
            r += int(p[5]) * 512; w += int(p[9]) * 512
    return w, r
def _start():
    os.sync()
    rss = _status("VmRSS:")
    open("/proc/self/clear_refs", "w").write("5")
    return rss
def _peak():
    return _status("VmHWM:")
'''
# Windows: psutil. The process's read / written bytes (io_counters) leave out paging I/O, so the
# reads of a mapped file are not in them: the device's bytes (disk_io_counters, machine-wide, on
# an otherwise idle machine) are the passes there. The peak is the working set's peak over the
# process's life (Windows cannot reset it; the setup only maps the file and reads one element).
WINDOWS_COUNTERS = r'''
import psutil
_me = psutil.Process()
def _io():
    c = _me.io_counters()
    return {"read_bytes": c.read_bytes, "write_bytes": c.write_bytes}
def _dev():
    c = psutil.disk_io_counters()
    return c.write_bytes, c.read_bytes
def _start():
    return _me.memory_info().rss
def _peak():
    return _me.memory_info().peak_wset
'''
WINDOWS = os.name == "nt"


def _proc_io(pid: int) -> dict:
    if WINDOWS:
        import psutil
        c = psutil.Process(pid).io_counters()
        return {"read_bytes": c.read_bytes, "write_bytes": c.write_bytes}
    io = {}
    for line in open(f"/proc/{pid}/io"):
        k, v = line.split(":")
        io[k] = int(v)
    return io


def _make_cgroup(limit: int):
    sys.path.insert(0, str(ROOT))
    try:
        from tests.scale.test_memory_safety import _make_cgroup as make
    except Exception:  # noqa: BLE001
        return None
    return make(limit)


def drop_caches() -> None:
    if WINDOWS:
        return  # no drop_caches: evict() reads another large file instead
    os.sync()
    try:
        Path("/proc/sys/vm/drop_caches").write_text("3")
    except OSError:
        pass


EVICTED: list[str] = []  # Windows: the files read before each measurement, for the run's settings


def evict(setup: str, workdir: Path) -> None:
    """Windows has no drop_caches: before a measurement, read the largest file of the working
    directory that the setup does not use (up to the RAM's size), so the standby list holds that
    file's pages rather than the measured one's."""
    import psutil
    names = [f for f in workdir.iterdir() if f.is_file() and f.name not in setup and f.stat().st_size >= GiB]
    if not names:
        return
    f = max(names, key=lambda x: x.stat().st_size)
    left = psutil.virtual_memory().total
    buf = bytearray(64 << 20)
    with open(f, "rb", buffering=0) as h:
        while left > 0 and h.readinto(buf):
            left -= len(buf)
    if f.name not in EVICTED:
        EVICTED.append(f.name)


# Plain sequential I/O for the `disk_raw` case (a measurement's setup): 8 MiB pieces from a
# page-aligned buffer; `direct` opens past the page cache.
RAW_IO = r'''
import mmap, ctypes
_PIECE = 8 << 20
def _raw_open(name, write, direct):
    if os.name == "nt":
        import msvcrt
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.restype = ctypes.c_void_p
        k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                                  ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
        flags = 0x08000000 | (0x20000000 if direct else 0)  # SEQUENTIAL_SCAN | NO_BUFFERING
        h = k.CreateFileW(name, 0x40000000 if write else 0x80000000, 1, None, 2 if write else 3, flags, None)
        if h in (None, ctypes.c_void_p(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        return msvcrt.open_osfhandle(h, os.O_BINARY)
    flags = (os.O_WRONLY | os.O_CREAT | os.O_TRUNC) if write else os.O_RDONLY
    return os.open(name, flags | (os.O_DIRECT if direct else 0), 0o644)
def _raw_read(name, direct):
    buf = mmap.mmap(-1, _PIECE)
    fd = _raw_open(name, False, direct)
    n = 0; t = time.perf_counter()
    while True:
        got = os.readv(fd, [buf]) if hasattr(os, "readv") else _win_read(fd, buf)
        if got <= 0:
            break
        n += got
    t = time.perf_counter() - t
    os.close(fd)
    return "%.0f MB/s (%d bytes)" % (n / t / 2**20, n)
def _win_read(fd, buf):
    import msvcrt
    got = ctypes.c_uint32(0)
    ok = ctypes.windll.kernel32.ReadFile(ctypes.c_void_p(msvcrt.get_osfhandle(fd)),
                                         (ctypes.c_char * _PIECE).from_buffer(buf), _PIECE, ctypes.byref(got), None)
    return got.value if ok else 0
def _raw_write(name, size, direct):
    buf = mmap.mmap(-1, _PIECE)
    buf[:] = np.random.default_rng(1).bytes(_PIECE)
    fd = _raw_open(name, True, direct)
    n = 0; t = time.perf_counter()
    while n < size:
        n += os.write(fd, buf)
    if not direct:
        os.fsync(fd)
    t = time.perf_counter() - t
    os.close(fd)
    return "%.0f MB/s (%d bytes)" % (n / t / 2**20, n)
'''


# The cases that need the past-RAM files.
BIG_CASES = ("past_ram", "entry_plans", "past_ram_linalg", "past_ram_io", "scorecard", "scorecard_pc", "eig_width",
             "hunt4_fixes", "hunt4", "strided", "mixed_matvec", "past_ram_writes", "selections", "unsigned_file",
             "packed_windows", "file_bands", "pc_queue", "disk_raw", "win_sparse", "win_disk_fixes")
PYTHON_DIR = ROOT / "python"  # --python: another build's package (an older commit's worktree)


def measure(setup: str, code: str, workdir: Path, limit: int | None = None, timeout: float | None = None) -> dict:
    """One measurement in a fresh process. Past `timeout` seconds the process is stopped and the
    result says so (`timed_out`): its seconds are a lower bound, its read / written bytes those of
    the whole process so far, and `observed` the engine's last progress line (its estimate)."""
    src = CHILD.format(python=str(PYTHON_DIR), setup=textwrap.dedent(setup), code=textwrap.dedent(code),
                       counters=WINDOWS_COUNTERS if WINDOWS else LINUX_COUNTERS)
    cg = _make_cgroup(limit) if limit else None
    if limit and cg is None:
        raise SystemExit(f"a {limit} byte memory limit needs a writable memory cgroup (root)")
    pre = (lambda: Path(cg[0]).write_text(str(os.getpid()))) if cg else None
    try:
        drop_caches()
        if WINDOWS:
            evict(setup, workdir)
        cmd = [sys.executable, "-c", src]
        if GUARD_FLOOR_MB:  # each measurement in a guard of its own: a stop ends that measurement only
            cmd = [sys.executable, str(ROOT / "benchmarks" / "guard.py"), "--floor-mb", str(GUARD_FLOOR_MB)] + \
                (["--commit-cap-mb", str(GUARD_CAP_MB)] if GUARD_CAP_MB else []) + ["--"] + cmd
        dev0 = _device() if WINDOWS else None
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             preexec_fn=pre, cwd=workdir, env=dict(os.environ, PYTHONPATH=str(PYTHON_DIR)))
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            child = _measured(p.pid)
            io = _proc_io(child)
            peak = _peak_of(child)
            dev = [b - a for a, b in zip(dev0, _device())] if dev0 else [0, 0]
            _kill_tree(p)
            out, err = p.communicate()
            progress = [x for x in err.replace("\r", "\n").splitlines() if "%" in x]
            return dict(seconds=float(timeout), timed_out=True, peak_growth_bytes=0, peak_bytes=peak,
                        written_bytes=io["write_bytes"], read_bytes=io["read_bytes"], device_written_bytes=dev[0],
                        device_read_bytes=dev[1], temp_files_peak=0, write_behind_passes=0, pressure="?",
                        extra=progress[-1].strip() if progress else None, guard=_guard_lines(err))
    finally:
        if cg:
            cg[1]()
    for line in out.splitlines():
        if line.startswith("RESULT "):
            return dict(json.loads(line[7:]), guard=_guard_lines(err))
    stops = [x for x in _guard_lines(err) if "stopped process" in x]
    if stops:
        raise GuardStop(stops[-1])
    raise RuntimeError(err[-3000:])


GUARD_FLOOR_MB = 0  # --guard-each: the memory floor of each measurement's own guard (benchmarks/guard.py)
GUARD_CAP_MB = 0  # --guard-commit-cap: its Windows commit cap (0: the guard's default, the RAM less 4 GiB)


class GuardStop(RuntimeError):
    """The measurement's guard stopped it: the memory, the commit room or a disk stayed short."""


def _guard_lines(err: str) -> list[str]:
    return [x.strip() for x in err.splitlines() if x.startswith("[guard]")]


def _device() -> list[int]:
    import psutil
    c = psutil.disk_io_counters()
    return [c.write_bytes, c.read_bytes]


def _measured(pid: int) -> int:
    """The measured process: `pid`, or under --guard-each the guard's child."""
    import psutil
    kids = psutil.Process(pid).children(recursive=True)
    return kids[-1].pid if GUARD_FLOOR_MB and kids else pid


def _peak_of(pid: int) -> int:
    import psutil
    m = psutil.Process(pid).memory_info()
    return getattr(m, "peak_wset", 0)


def _kill_tree(p: subprocess.Popen) -> None:
    import psutil
    for k in psutil.Process(p.pid).children(recursive=True):
        k.kill()
    p.kill()


def start_balloon(gib: float) -> subprocess.Popen:
    """A process that writes every page of `gib` GiB and holds it until it is killed."""
    code = ("import sys, time, numpy as np\n"
            f"b = np.ones({int(gib * GiB) // 8}, dtype=np.float64)\n"
            "print('ready', flush=True)\nwhile True:\n    time.sleep(60)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    if p.stdout.readline().strip() != "ready":
        raise SystemExit("the balloon did not start")
    return p


def _balloon_alive(balloon: subprocess.Popen | None) -> None:
    """A timed run under --balloon means nothing once the balloon is gone (a build beside it can
    OOM it): checked before and after every measurement, and the run stops."""
    if balloon is not None and balloon.poll() is not None:
        raise SystemExit(f"the balloon died (exit {balloon.returncode}): the measurements since are not under pressure")


def make_pycauset(work: Path, name: str, n: int, seed: int, int8: bool = False) -> None:
    """A random float64 (or int8) n x n matrix saved as `name.pycauset` (by way of a .npy deleted after)."""
    make_npy(work / f"{name}.npy", n, seed, int8)
    save = f"import pycauset as pc; pc.save(pc.load_npy('{name}.npy', mmap_mode='c'), '{name}.pycauset')"
    subprocess.run([sys.executable, "-c", save], cwd=work, env=dict(os.environ, PYTHONPATH=str(PYTHON_DIR)),
                   check=True)
    (work / f"{name}.npy").unlink()


def make_npy(path: Path, n: int, seed: int, int8: bool = False) -> None:
    """Random float64 values in [0, 1), or int8 values in [-100, 100]."""
    if path.exists():
        return
    import numpy as np
    rng = np.random.default_rng(seed)
    # Plain writes, not a writable mapping: past the RAM, a mapping's dirty pages crowd the memory
    # (Windows keeps them on its modified list) while a write goes out as it is made.
    with open(path, "wb") as f:
        np.lib.format.write_array_header_1_0(f, {"descr": "|i1" if int8 else "<f8", "fortran_order": False,
                                                 "shape": (n, n)})
        for i in range(0, n, 1000):
            rows = (min(1000, n - i), n)
            (rng.integers(-100, 100, rows, dtype=np.int8, endpoint=True) if int8 else rng.random(rows)).tofile(f)


def cases(work: Path, big_n: int = 46000) -> dict:
    files = "pc._native._set_thread_placement(1 << 20)\n"  # a placement request: files above 1 MiB
    m12 = "N = 12000\nA = pc.matrix(rng.random((N, N))); B = pc.matrix(rng.random((N, N)))\n"
    m8 = ("N = 8000\nA = pc.matrix(rng.random((N, N))); B = pc.matrix(rng.random((N, N)))\n"
          "v = pc.vector(rng.random(N))\n")
    ab16 = "A = pc.load_npy('a16k.npy'); B = pc.load_npy('b16k.npy'); A[0, 0]; B[0, 0]\n"
    out = {}
    th = {}
    for where, pre in (("file", files), ("ram", "")):
        th[f"from_numpy[{where}]"] = (pre + "N = 12000\na = rng.random((N, N))\n", "A = pc.matrix(a)", None)
        th[f"add[{where}]"] = (pre + m12, "C = A + B", None)
        th[f"multiply[{where}]"] = (pre + m12, "C = A * B", None)
        th[f"copy[{where}]"] = (pre + m12, "C = A.copy()", None)
        th[f"transpose_copy[{where}]"] = (pre + m12, "C = A.T.copy()", None)
        th[f"inv[{where}]"] = (pre + m12, "C = pc.inv(A)", None)
    out["placement"] = (th, 3)
    out["writebehind"] = ({
        "matmul[file]": (files + ab16, "C = pc.materialize(A @ B)", 12 * GiB),
        "matmul[file,write_behind_off]": (files + ab16 + "pc._native._set_io_hints(False, True, True)\n",
                                          "C = pc.materialize(A @ B)", 12 * GiB),
        "matmul[ram]": (ab16, "C = pc.materialize(A @ B)", 12 * GiB),
    }, 1)
    out["matmul_ooc"] = ({"matmul[file,3GB]": (files + ab16, "C = pc.materialize(A @ B)", 3 * GiB)}, 1)
    sprinkle = ("N = 150000\nc = pc.spacetime.MinkowskiDiamond(2).sprinkle(N, seed=1); C = c.C\n"
                "ones = pc.vector(np.ones(N))\n")
    out["causal_axis"] = ({
        "sum_axis1[file]": (files + sprinkle, "s = pc.sum(C, axis=1)", None),
        "sum_axis1[ram]": (sprinkle, "s = pc.sum(C, axis=1)", None),
        "C@ones": (sprinkle, "s = C @ ones", None),
    }, 1)
    out["lazy"] = ({
        "A@v": (m8, "w = A @ v", None),
        "(A+B)@v": (m8, "w = (A + B) @ v", None),
        "sum(A*B)": (m8, "s = pc.sum(A * B)", None),
        "trace(A@B)": (m8, "t = pc.trace(A @ B)", None),
        "A+B+A": (m8, "C = A + B + A; C[0, 0]", None),
        "A[:,:half]@v": (m8 + "h = pc.vector(np.ones(N // 2))\n", "w = A[:, : N // 2] @ h", None),
    }, 3)
    out["load_npy"] = ({
        "load_npy": ("", "A = pc.load_npy('a16k.npy'); A[5, 5]", None),
        "load_npy[mmap_mode=c]": ("", "A = pc.load_npy('a16k.npy', mmap_mode='c'); A[5, 5]", None),
        "load_npy[mmap_mode=c]+sum": ("", "A = pc.load_npy('a16k.npy', mmap_mode='c'); s = pc.sum(A)", None),
        "load[.pycauset]": ("", "A = pc.load('a16k.pycauset'); A[5, 5]", None),
    }, 1)
    out["iadd"] = ({
        "iadd": (m8, "A += 1.0; A[0, 0]", None),
        "add_into_new": (m8, "C = A + 1.0; C[0, 0]", None),
    }, 3)
    a16 = "A = pc.load('a16k.pycauset'); A[0, 0]\n"
    red = {}
    for where, lim in (("free", None), ("1GB", GiB)):
        red[f"sum[{where}]"] = (a16, "s = pc.sum(A)", lim)
        red[f"sum_axis0[{where}]"] = (a16, "s = pc.sum(A, axis=0)", lim)
        red[f"sum_axis1[{where}]"] = (a16, "s = pc.sum(A, axis=1)", lim)
        red[f"max[{where}]"] = (a16, "s = pc.max(A)", lim)
        red[f"norm[{where}]"] = (a16, "s = pc.norm(A)", lim)
        red[f"sum(A.T,axis=0)[{where}]"] = (a16, "s = pc.sum(A.T, axis=0)", lim)
    red["causal_sum"] = (sprinkle, "s = pc.sum(C)", None)
    red["causal_sum_axis0"] = (sprinkle, "s = pc.sum(C, axis=0)", None)
    red["causal_sum_axis1"] = (sprinkle, "s = pc.sum(C, axis=1)", None)
    out["reduce"] = (red, 1)
    out["chain"] = ({
        "A@v": (m8, "w = A @ v", None),
        "A@(B@v)": (m8, "w = A @ (B @ v)", None),
        "(A@B)@v": (m8, "w = (A @ B) @ v", None),
        "A@B@A@v": (m8, "w = A @ B @ A @ v", None),
        "matrix_power(A,3)@v": (m8, "w = pc.matrix_power(A, 3) @ v", None),
        "eigvals_arnoldi(A,4)": (m8, "e = pc.eigvals_arnoldi(A, 4)", None),
        "eigvals_arnoldi(2*(A+B),4)": (m8, "e = pc.eigvals_arnoldi(2 * (A + B), 4)", None),
    }, 1)
    lin = {}
    m12v = m12 + "b = pc.vector(rng.random(N))\n"
    for where, pre in (("file", files), ("ram", "")):
        lin[f"solve[{where}]"] = (pre + m12v, "x = pc.solve(A, b)", None)
        lin[f"det[{where}]"] = (pre + m12, "d = pc.det(A)", None)
        lin[f"slogdet[{where}]"] = (pre + m12, "d = pc.slogdet(A)", None)
        lin[f"lu[{where}]"] = (pre + m12, "f = pc.lu(A)", None)
        lin[f"qr[{where}]"] = (pre + m12, "f = pc.qr(A)", None)
    s16 = "S = pc.load('s16k.pycauset'); S[0, 0]\n"
    for where, lim in (("free", None), ("1GB", GiB), ("512MB", GiB // 2)):
        lin[f"eigvalsh_k4[{where}]"] = (s16, "e = pc.eigvalsh(S, k=4)", lim)
    out["linalg"] = (lin, 1)
    io = {}
    io["save(A+B)"] = (m12, "pc.save(A + B, 'tmp_out.pycauset')", None)
    io["save(C=A+B)"] = (m12 + "C = A + B; C[0, 0]\n", "pc.save(C, 'tmp_out.pycauset')", None)
    for where, lim in (("free", None), ("1GB", GiB)):
        io[f"save(file)[{where}]"] = (a16, "pc.save(A, 'tmp_out.pycauset')", lim)
        io[f"save_npy(file)[{where}]"] = (a16, "pc.save_npy(A, 'tmp_out.npy')", lim)
        io[f"convert_file(npy)[{where}]"] = ("", "pc.convert_file('a16k.npy', 'tmp_out.pycauset')", lim)
    io["load_npz(8k)"] = ("", "A = pc.load_npz('a8k.npz'); A[5, 5]", None)
    io["pickle(8k)"] = (m8 + "import pickle\n", "b = pickle.dumps(A)", None)
    out["io"] = (io, 1)
    # Round 3 (2026-12-19, after memory plan steps 1-4 and #199): the open entries re-tested,
    # each named by its catalog number. n = 12,000 file-backed (1.15 GB, opened from .pycauset)
    # inside a 1 GiB limit unless the name says otherwise.
    a12 = "A = pc.load('a12k.pycauset'); A[0, 0]; N = A.shape[0]\n"
    ab12 = a12 + "B = pc.load('b12k.pycauset'); B[0, 0]\n"
    v12 = a12 + "v = pc.vector(rng.random(N))\n"
    def s2d(n):
        return (f"N = {n}\nc = pc.spacetime.MinkowskiDiamond(2).sprinkle(N, seed=1); C = c.C\n"
                "v = pc.vector(rng.random(N))\n")
    rt = {
        "470:A+A.T[1GB]": (a12, "C = A + A.T; C[0, 0]", GiB),
        "493:trace(A@B)[1GB]": (ab12, "t = pc.trace(A @ B)", GiB),
        "494:A.T.copy()[1GB]": (a12, "C = A.T.copy(); C[0, 0]", GiB),
        "A@v[1GB]": (v12, "w = A @ v", GiB),
        "500:A[:half]@v[1GB]": (v12 + "h = pc.vector(rng.random(N // 2))\n", "w = A[: N // 2] @ v", GiB),
        "500:A[:,:half]@v[1GB]": (v12 + "h = pc.vector(rng.random(N // 2))\n", "w = A[:, : N // 2] @ h", GiB),
        "501:A[::-1]@v[1GB]": (v12, "w = A[::-1] @ v", GiB),
        "501:(2*A)@v[1GB]": (v12, "w = (2 * A) @ v", GiB),
        "502:save(A)[1GB]": (a12, "pc.save(A, 'tmp_out.pycauset')", GiB),
        "524:(A+B)@v[1GB]": (ab12 + "v = pc.vector(rng.random(N))\n", "w = (A + B) @ v", GiB),
    }
    for w in (2, 4, 16, 64):
        rt[f"496:A@X{w}[1GB]"] = (a12 + f"X = pc.matrix(rng.random((N, {w})))\n", "Y = A @ X; Y[0, 0]", GiB)
    rt["486:grid4causal@v"] = ("cs = [pc.spacetime.MinkowskiDiamond(2).sprinkle(5000, seed=i).C for i in range(4)]\n"
                               "Z = pc.zeros((5000, 5000), dtype='int8')\n"
                               "G = pc.block([[cs[0], Z, Z, Z], [Z, cs[1], Z, Z],\n"
                               "              [Z, Z, cs[2], Z], [Z, Z, Z, cs[3]]])\n"
                               "v = pc.vector(rng.random(20000))\n", "w = G @ v", None)
    rt["486:grid2x2dense@v"] = ("D = [pc.matrix(rng.random((10000, 10000))) for _ in range(4)]\n"
                                "G = pc.block([[D[0], D[1]], [D[2], D[3]]])\nv = pc.vector(rng.random(20000))\n",
                                "w = G @ v", None)
    rt["488:matrix_power(C,3)@v"] = (s2d(20000), "w = pc.matrix_power(C, 3) @ v", None)
    rt["489:(C.T@C)@v"] = (s2d(20000), "w = (C.T @ C) @ v", None)
    rt["490:C&(C@C)"] = (s2d(20000), "P = C & (C @ C); P[0, 0]", None)
    rt["491:sum(C@C,axis=1)"] = (s2d(20000), "s = pc.sum(C @ C, axis=1)", None)
    rt["492:diagonal(A@B)"] = ("A = pc.matrix(rng.random((3000, 3000))); B = pc.matrix(rng.random((3000, 3000)))\n",
                               "d = pc.diagonal(A @ B)", None)
    rt["497:trace(C@C)"] = (s2d(100000), "t = pc.trace(C @ C)", None)
    rt["498:(C+C.T)@v"] = (s2d(100000), "w = (C + C.T) @ v", None)
    rt["498:C@v"] = (s2d(100000), "w = C @ v", None)
    rt["499:(C+2C)@v[1GB]"] = (s2d(100000), "w = (C + 2 * C) @ v", GiB)
    rt["485:C@X4"] = (s2d(10000) + "X = pc.matrix(rng.random((N, 4)))\n", "Y = C @ X; Y[0, 0]", None)
    out["retest"] = (rt, 1)
    # Round 3's new entries (538-542): what the revamp does not cover.
    s2d100 = s2d(100000)
    loop = "for i in range(100):\n    w = A[i:i + 1, :1]; A[i, 0] = 1.0\n"
    ht = {
        "538:write[file]": (a12, "A[0, 0] = 1.0", None),
        "538:window+write[file]": (a12 + "W = A[:2, :2]\n", "A[0, 0] = 1.0", None),
        "538:window+write[file,1GB]": (a12 + "W = A[:2, :2]\n", "A[0, 0] = 1.0", GiB),
        "538:pending+write[ram]": ("N = 8000\nA = pc.matrix(rng.random((N, N))); B = pc.matrix(rng.random((N, N)))\n"
                                   "P = A @ B\n", "A[0, 0] = 1.0", None),
        "538:window_loop[ram,4000]": ("A = pc.matrix(rng.random((4000, 4000)))\n", loop, None),
        "538:window_loop[numpy,4000]": ("A = rng.random((4000, 4000))\n", loop, None),
        "539:eigvals_skew(PJ,4)[50k]": (s2d(50000) + "P = c.pauli_jordan()\n",
                                        "try:\n    e = pc.eigvals_skew(P, 4)\nexcept MemoryError as x:\n"
                                        "    EXTRA = 'MemoryError: ' + str(x)[:120]\n", None),
        "539:eigvals(PJ)[50k]": (s2d(50000) + "P = c.pauli_jordan()\n",
                                 "try:\n    e = pc.eigvals(P)\nexcept MemoryError as x:\n"
                                 "    EXTRA = 'MemoryError: ' + str(x)[:120]\n", None),
    }
    for n in (6000, 12000):
        ht[f"540:S@S[closure,{n}]"] = (s2d(n) + "S = C + C.T; S[0, 0]\n", "R = S @ S; R[0, 0]", None)
        ht[f"540:S@S[dense_int8,{n}]"] = (s2d(n) + "S = (C + C.T).copy(); S[0, 0]\n", "R = S @ S; R[0, 0]", None)
    for name, code in (("sum(C)", "pc.sum(C)"), ("count_nonzero(C)", "pc.count_nonzero(C)"), ("max(C)", "pc.max(C)"),
                       ("trace(C)", "pc.trace(C)"), ("diagonal(C)", "pc.diagonal(C)"), ("norm(C)", "pc.norm(C)"),
                       ("C[5]", "C[5]"), ("C[:,5]", "C[:, 5]"), ("sum(2*C)", "pc.sum(2 * C)"),
                       ("var(C)", "pc.var(C)"), ("count_nonzero(L)", "pc.count_nonzero(c.L)"),
                       ("sum(L)", "pc.sum(c.L)")):
        ht[f"541:{name}[100k]"] = (s2d100, "x = " + code, None)
    g = ab12 + "G = pc.block([[A, B], [B, A]])\nv = pc.vector(rng.random(2 * N)); h = pc.vector(rng.random(N))\n"
    ht["486:grid2x2file@v[1GB]"] = (g, "w = G @ v", GiB)
    ht["486:four_leaf_matvecs[1GB]"] = (g, "w = A @ h; w = B @ h; w = B @ h; w = A @ h", GiB)
    out["hunt"] = (ht, 1)
    # Past the machine's RAM for real (no cgroup): a 17 GB float64 matrix (n = 46,000) opened from
    # .pycauset on a 15 GB machine, run by this build and by an older one (--python) on the same
    # file. Linux's default overcommit refuses the copy-on-write mapping of a file larger than
    # RAM + swap (catalog 543): these runs need vm.overcommit_memory = 1.
    an, sn = _big_names(big_n)
    big = (f"A = pc.load('{an}'); A[0, 0]; N = A.shape[0]\n"
           "v = pc.vector(rng.random(N))\n")
    out["past_ram"] = ({
        "A@v": (big, "w = A @ v", None),
        "A.T@v": (big, "w = A.T @ v", None),
        "sum(A)": (big, "s = pc.sum(A)", None),
        "sum(A,axis=0)": (big, "s = pc.sum(A, axis=0)", None),
        "sum(A.T,axis=0)": (big, "s = pc.sum(A.T, axis=0)", None),
        "A@X4": (big + "X = pc.matrix(rng.random((N, 4)))\n", "Y = A @ X; Y[0, 0]", None),
        "A+1": (big, "C = A + 1.0; C[0, 0]", None),
        "A+A.T": (big, "C = A + A.T; C[0, 0]", None),
        "A.T.copy()": (big, "C = A.T.copy(); C[0, 0]", None),
        "symmetric(A)": (big, "r = pc._native._has_structure(A, 'symmetric', 1e-5, 1e-8)", None),
        "eigvalsh_k4": (big, "e = pc.eigvalsh(A, k=4)", None),
        "save(A)": (big, "pc.save(A, 'tmp_out.pycauset')", None),
    }, 1)
    # The write route (core/RangeWriter.hpp, catalog 568 / 569): results past the RAM written
    # through the call's sink, by explicit writes (the default) and through the mapping (writes off).
    off = big + "pc._native._set_explicit_writes(0)\n"
    out["past_ram_writes"] = ({
        "A+1": (big, "C = A + 1.0; C[0, 0]", None),
        "A+1[mapped]": (off, "C = A + 1.0; C[0, 0]", None),
        "A.T.copy()": (big, "C = A.T.copy(); C[0, 0]", None),
        "A.T.copy()[mapped]": (off, "C = A.T.copy(); C[0, 0]", None),
        "A+A.T": (big, "C = A + A.T; C[0, 0]", None),
        "A+A.T[mapped]": (off, "C = A + A.T; C[0, 0]", None),
    }, 1)
    # Two operands past the RAM together (memory plan step 7): two 9.25 GB float64 matrices
    # (n = 34,000) on a 15 GB machine, each fitting alone, neither cached when the call starts.
    # `past_ram_pair_46k`: two 17 GB ones (n = 46,000), neither fitting (an n^2 temporary goes to
    # a file). Each case's files take the disk (18.5 / 34 GB): run them one at a time.
    for case, tag in (("past_ram_pair", "34k"), ("past_ram_pair_46k", "46k")):
        pair = f"A = pc.load('a{tag}.pycauset'); B = pc.load('b{tag}.pycauset'); A[0, 0]; B[0, 0]\n"
        out[case] = ({"trace(A@B)": (pair, "t = pc.trace(A @ B)", None)}, 1)
    # Save and load past the RAM (memory plan step 8): the 17 GB matrix saved, exported to .npy
    # (a46k.npy is that export, kept by hand: two 17 GB files and a result do not fit the cloud
    # disk at once, so the .pycauset is deleted before the .npy cases), the .npy loaded and
    # converted back.
    out["past_ram_io"] = ({
        "save(A)": (big, "pc.save(A, 'tmp_out.pycauset')", None),
        "save_npy(A)": (big, "pc.save_npy(A, 'tmp_out.npy')", None),
    }, 1)
    out["past_ram_npy"] = ({  # (a46k.npy: past_ram_io's save_npy output)
        "load_npy": ("", "A = pc.load_npy('a46k.npy'); A[5, 5]", None),
        "load_npy+sum": ("", "A = pc.load_npy('a46k.npy'); s = pc.sum(A)", None),
        "convert_file(npy)": ("", "pc.convert_file('a46k.npy', 'tmp_out.pycauset')", None),
    }, 1)
    # In place (memory plan step 9, catalog 526): A += x written into A's storage. In RAM, n = 8,000
    # (512 MB); past the RAM, a 17 GB matrix that is a computed result (a temporary file, written
    # whole in the setup), not a loaded file (whose written pages would be private memory: there
    # the result goes to a new file either way). The old build makes a new full matrix each time.
    m8i = "N = 8000\nA = pc.matrix(rng.random((N, N))); B = pc.matrix(rng.random((N, N)))\n"
    out["inplace_ram"] = ({
        "A+=1[8k]": (m8i, "A += 1.0", None),
        "A*=B[8k]": (m8i, "A *= B", None),
        "A+=A[8k]": (m8i, "A += A", None),
    }, 3)
    # trace(A @ A) in RAM (PR 472's review: the mirrored route's blocks, sized for the reads past
    # RAM, made it 1.6-5x slower here; the 1,024 blocks inside the read tiles keep both speeds).
    out["inram_trace"] = ({
        f"trace(A@A)[{n // 1000}k]": (
            f"N = {n}\nA = pc.matrix(rng.standard_normal((N, N)))\n", "t = pc.trace(A @ A)", None)
        for n in (2000, 4000, 8000, 12000)
    }, 5)
    full = f"N = {big_n}\nA = pc.full((N, N), 0.5); A[0, 0]\n"
    out["past_ram_inplace"] = ({
        "A+=1": (full, "A += 1.0; A[5, 5]", None),
        "A*=A": (full, "A *= A; A[5, 5]", None),
    }, 1)
    # Producers with no operand (W9, week-plan/shared-writer.md): a new matrix written whole by a
    # fill, past the RAM (the 17 GB float64 n = big_n; a 10.5 GB bool n = 300,000, 2.1x at
    # --balloon 10) and in RAM (n = 8,000, 512 MB).
    out["producers"] = ({
        "full": (f"N = {big_n}\n", "A = pc.full((N, N), 0.5); A[5, 5]", None),
        "full[mapped]": (f"N = {big_n}\npc._native._set_explicit_writes(0)\n",
                         "A = pc.full((N, N), 0.5); A[5, 5]", None),
        "ones": (f"N = {big_n}\n", "A = pc.ones((N, N)); A[5, 5]", None),
        "fill": (f"N = {big_n}\nA = pc.zeros((N, N)); A[0, 0]\n", "A.fill(2.0); A[5, 5]", None),
        "full_bool[300k]": ("N = 300000\n", "B = pc.full((N, N), True); B[5, 5]", None),
        "full[ram,8k]": ("N = 8000\n", "for _ in range(5):\n    A = pc.full((N, N), 0.5); A[5, 5]\n", None),
        "full_bool[ram,40k]": ("N = 40000\n", "for _ in range(5):\n    B = pc.full((N, N), True); B[5, 5]\n", None),
    }, 1)
    # A lazy product saved (catalog 530): computed straight into the file's payload section, not
    # into a temporary first. X @ Y of 64-wide operands, so the result's write is the cost: n =
    # 12,000 (1.15 GB) with the memory free, and the 17 GB result (n = big_n) past the RAM.
    def xy(n):
        return f"N = {n}\nX = pc.matrix(rng.random((N, 64))); Y = pc.matrix(rng.random((64, N)))\n"
    out["save_product"] = ({
        "save(X@Y)[12k]": (xy(12000), "pc.save(X @ Y, 'tmp_out.pycauset')", None),
        "save(X@Y)": (xy(big_n), "pc.save(X @ Y, 'tmp_out.pycauset')", None),
        "save(C=X@Y)+sum(C)": (xy(big_n), "C = X @ Y; pc.save(C, 'tmp_out.pycauset'); C[5, 5]; s = pc.sum(C)", None),
    }, 1)
    # Thin products in RAM (496's fix runs them as the panel product on every route): its cost
    # where everything fits, n = 8,000 (512 MB) and 20,000 (3.2 GB).
    thin = {}
    for n in (8000, 20000):
        for w in (2, 4, 16, 64):
            thin[f"A@X{w}[{n}]"] = (f"A = pc.matrix(rng.random(({n}, {n}))); X = pc.matrix(rng.random(({n}, {w})))\n",
                                    "for _ in range(5):\n    Y = A @ X; Y[0, 0]\n", None)
    out["thin_ram"] = (thin, 3)
    # Past RAM, linear algebra: top-k eigenvalues of a symmetric n = 46,000 (8.5 GB packed, A + A.T
    # of the matrix above) and a product at n = 30,000 (two 7.2 GB operands, one file read twice).
    out["past_ram_linalg"] = ({
        "eigvalsh_k4(S)": (f"S = pc.load('{sn}'); S[0, 0]\n", "e = pc.eigvalsh(S, k=4)", None),
        "A@A[30k]": ("A = pc.load('a30k.pycauset'); A[0, 0]\n", "C = A @ A; C[0, 0]", None),
    }, 1)
    # The scorecard (documentation/dev/FINISH_R2_WEEK.md, rows 1-12): the week's finish line, one
    # group past the RAM for any two builds (--python). Names start with the row's number. On the
    # cloud: the 17 GB matrix with --balloon 10 (3.3x), its 8.5 GB packed A + A.T (1.6x), the 7.2 GB
    # n = 30,000 operand of A @ A; rows 9, 11 and 12 also have in-RAM cases (their own sizes).
    # Not here: row 7's convert_file (a second 17 GB file does not fit beside the result), row 10
    # (measured through the others' write-behind passes, and on Windows).
    def refuse(code):  # a refusal is the row's answer: its time and message, not an error
        return f"try:\n    {code}\nexcept MemoryError as x:\n    EXTRA = 'MemoryError: ' + str(x)[:160]\n"
    sc = {
        "1:A@v": (big, "w = A @ v", None),
        "1:A.T@v": (big, "w = A.T @ v", None),
        "1:sum(A)": (big, "s = pc.sum(A)", None),
        "1:sum(A,axis=0)": (big, "s = pc.sum(A, axis=0)", None),
        "1:sum(A.T,axis=0)": (big, "s = pc.sum(A.T, axis=0)", None),
        "1:A+1": (big, "C = A + 1.0; C[0, 0]", None),
        "2:A@X4": (big + "X = pc.matrix(rng.random((N, 4)))\n", "Y = A @ X; Y[0, 0]", None),
        "2:A@X64": (big + "X = pc.matrix(rng.random((N, 64)))\n", "Y = A @ X; Y[0, 0]", None),
        "3:A@A[30k]": ("A = pc.load('a30k.pycauset'); A[0, 0]\n", "C = A @ A; C[0, 0]", None),
        "4:A+A.T": (big, "C = A + A.T; C[0, 0]", None),
        "4:A.T.copy()": (big, "C = A.T.copy(); C[0, 0]", None),
        "4:symmetric(A)": (big, "r = pc._native._has_structure(A, 'symmetric', 1e-5, 1e-8)", None),
        "5:eigvalsh_k4(S)": (f"S = pc.load('{sn}'); S[0, 0]\n", "e = pc.eigvalsh(S, k=4)", None),
        "6:trace(A@A)": (big, "t = pc.trace(A @ A)", None),
        "7:save(A)": (big, "pc.save(A, 'tmp_out.pycauset')", None),
        "7:save_npy(A)": (big, "pc.save_npy(A, 'tmp_out.npy')", None),
        "8:A+=1": (big, "A += 1.0; A[0, 0]", None),
        "9:(A+A)@v": (big, "w = (A + A) @ v", None),
        "9:sum(C,axis=1)[150k]": (sprinkle, "s = pc.sum(C, axis=1)", None),
        "9:(C+2C)@v[100k]": (s2d100, "w = (C + 2 * C) @ v", None),
        "11:det(A)": (big, refuse("d = pc.det(A)"), None),
        "11:solve(A,v)": (big, refuse("x = pc.solve(A, v)"), None),
        "11:inv(A)": (big, refuse("B = pc.inv(A); B[0, 0]"), None),
        "11:eigvals_skew(PJ,4)[50k]": (s2d(50000) + "P = c.pauli_jordan()\n",
                                       refuse("e = pc.eigvals_skew(P, 4)"), None),
        "12:A@B[ram,8k]": (m8, "C = pc.materialize(A @ B)", None),
    }
    out["scorecard"] = (sc, 1)
    # Row 3 where the 30k operands fit the RAM (the PC's 34 GB): A @ A of the big file, operand and
    # result past the RAM together (n = 54,000: 2 x 23 GB on 34 GB). Not in `scorecard`: on the
    # cloud's 4 cores at n = 46,000 it is hours.
    out["scorecard_pc"] = ({"3:A@A": (big, "C = A @ A; C[0, 0]", None)}, 1)
    # Windows sparse backing files (PR 626, audit finding 1): saves that fit (1 GB, 10 GB), the copy
    # of a .npy past the free memory (catalog 537; a54k.npy, made by hand with save_npy, and
    # --balloon), and a tiled product past the RAM followed by a full read of its result (a sparse
    # file's clusters are allocated in write order: fragmentation would slow the read).
    full = "N = {n}\nA = pc.full((N, N), 0.5); A[0, 0]\n"
    out["win_sparse"] = ({
        "save[1GB]": (full.format(n=11180), "pc.save(A, 'tmp_out.pycauset')", None),
        "save[10GB]": (full.format(n=35355), "pc.save(A, 'tmp_out.pycauset')", None),
        "load_npy[54k]": ("", "A = pc.load_npy('a54k.npy'); A[5, 5]", None),
        "A@A+sum(C)": (big, "C = A @ A; C[0, 0]\nimport time as _t; _t0 = _t.perf_counter(); s = pc.sum(C)\n"
                       "EXTRA = f'sum(C) {_t.perf_counter() - _t0:.1f} s'", None),
    }, 1)
    # The reviewer's checks of PRs 625 / 626: a result's extents and a full explicit read of it, and
    # (625) a read of a file being written back while a second thread makes and frees file-backed
    # matrices (its longest make + free is the lock's cost).
    readback = ("\nimport time as _t, subprocess as _sp\n"
                "_f = C.backing_file\n"
                "try:\n    _x = _sp.run(['fsutil', 'file', 'queryextents', _f], capture_output=True, text=True,"
                " timeout=600)\n"
                "    _ext = len([l for l in _x.stdout.splitlines() if l.strip().startswith('VCN')])"
                " or _x.stdout[:80] + _x.stderr[:80]\n"
                "except Exception as _e:\n    _ext = repr(_e)[:80]\n"
                "pc._native._set_explicit_reads(2, 0)\n"
                "_t0 = _t.perf_counter(); s = pc.sum(C)\n"
                "EXTRA = f'extents {_ext}; explicit sum(C) {_t.perf_counter() - _t0:.1f} s'")
    churn = ("import threading as _th, time as _t\n_worst = [0.0]; _n = [0]; _done = [False]\n"
             "def _churn():\n    while not _done[0]:\n        _a = _t.perf_counter()\n"
             "        _m = pc.zeros((2000, 2000), storage='disk'); _m[0, 0] = 1.0; del _m\n"
             "        _worst[0] = max(_worst[0], _t.perf_counter() - _a); _n[0] += 1; _t.sleep(0.05)\n")
    out["win_disk_fixes"] = ({
        "A+1+read": (big, "C = A + 1.0; C[0, 0]" + readback, None),
        "A+1[mapped]+read": (big + "pc._native._set_explicit_writes(0)\n", "C = A + 1.0; C[0, 0]" + readback, None),
        "A@A[54k]+read": (big, "C = A @ A; C[0, 0]" + readback, None),
        "flush:A+1[mapped];sum[explicit]+churn": (
            big + "pc._native._set_explicit_writes(0)\n" + churn,
            "B = A + 1.0; B[0, 0]\npc._native._set_explicit_reads(2, 0)\n"
            "_w = _th.Thread(target=_churn); _w.start(); _t0 = _t.perf_counter(); s = pc.sum(B);"
            " _ts = _t.perf_counter() - _t0\n"
            "_done[0] = True; _w.join()\n"
            "EXTRA = f'sum(B) {_ts:.1f} s; churn {_n[0]} make+free, worst {_worst[0] * 1000:.0f} ms'", None),
    }, 1)
    # Catalog 551: narrow reads of the 17 GB file (a column, a diagonal, a window of 8 or N/2
    # columns): the read-around of each fault against the runs' own pages.
    out["strided"] = ({
        "A[:,5]": (big, "x = A[:, 5].copy(); x[0]", None),
        "A.T[5]": (big, "x = A.T[5].copy(); x[0]", None),
        "trace(A)": (big, "s = pc.trace(A)", None),
        "diagonal(A)": (big, "s = pc.diagonal(A); s[0]", None),
        "A[:,:8].copy()": (big, "C = A[:, :8].copy(); C[0, 0]", None),
        "sum(A[:,:8])": (big, "s = pc.sum(A[:, :8])", None),
        "A[:,:8]@v": (big, "w = A[:, :8] @ v[:8]", None),
        "A[:,:N//2].copy()": (big, "C = A[:, :N // 2].copy(); C[0, 0]", None),
        "save(A[:,:N//2])": (big, "pc.save(A[:, :N // 2], 'tmp_out.pycauset')", None),
        "A[i,j][20k]": (big + "i = np.random.default_rng(1).integers(0, N, 20000)\n"
                              "j = np.random.default_rng(2).integers(0, N, 20000)\n", "x = A[i, j]; x[0]", None),
        # Catalog 559: writes into the loaded file (a write costs what it writes).
        "559:A[5]=1": (big, "A[5] = 1.0", None),
        "559:A[:,5]=1": (big, "A[:, 5] = 1.0", None),
        "559:A[:,:8]=0.5": (big, "A[:, :8] = 0.5", None),
    }, 1)
    # A15 (catalog 501 variants): stepped selections times a vector, read where they are used
    # (the gathered copy was written first: 8.5 GB for A[::2]).
    out["selections"] = ({
        "A[::2]@v": (big, "w = A[::2] @ v", None),
        "A[:,::2]@v": (big, "w = A[:, ::2] @ v[::2]", None),
        "A[::2,::2]@v": (big, "w = A[::2, ::2] @ v[::2]", None),
        "A[::-1]@v": (big, "w = A[::-1] @ v", None),
        "v@A[::2]": (big, "w = v[::2] @ A[::2]", None),
        "A.T[::2]@v": (big, "w = A.T[::2] @ v", None),
    }, 1)
    # Catalog 554: the Gram product of a thin X (8 rows) whose n x n result is past the memory.
    out["gram_thin"] = ({
        f"X.T@X[8x{n // 1000}k]": (f"X = pc.matrix(rng.random((8, {n})))\n", "P = pc.materialize(X.T @ X)", None)
        for n in (30000, 46000)
    }, 1)
    # Catalog 555: the 17 GB float64 file times a float32 vector (a float32 result), both sides.
    v32 = big + "v = pc.vector(rng.random(N).astype(np.float32))\n"
    out["mixed_matvec"] = ({
        "A.T@v32": (v32, "w = A.T @ v", None),
        "v32@A": (v32, "w = v @ A", None),
        "A@v32": (v32, "w = A @ v", None),
    }, 1)
    # Hunt round 4: an int32 file (n = 46,000, 8.5 GB; 1.6x at --balloon 10), made from the 17 GB one
    # as (A * 1000).astype(int32) and saved as i46k.pycauset (by hand; not made here).
    ib = "A = pc.load('i46k.pycauset'); A[0, 0]; N = A.shape[0]\n"
    out["int_file"] = ({
        "iA@v": (ib + "v = pc.vector(np.ones(N))\n", "w = A @ v", None),
        "iA@iv": (ib + "v = pc.vector(np.ones(N, dtype=np.int32))\n", "w = A @ v", None),
        "iA@X4": (ib + "X = pc.matrix(rng.random((N, 4)))\n", "Y = A @ X; Y[0, 0]", None),
        "iA+iA.T": (ib, "C = A + A.T; C[0, 0]", None),
        "iA+1": (ib, "C = A + 1; C[0, 0]", None),
        "abs(iA)": (ib, "C = abs(A); C[0, 0]", None),
        "asarray(iA[:8000])": (ib, "x = np.asarray(A[:8000]); x[0, 0]", None),
        "asarray(iA[:8000].T)": (ib, "x = np.asarray(A[:8000].T); x[0, 0]", None),
        "max(iA)": (ib, "s = pc.max(A)", None),
    }, 1)
    # A16 (catalog 563): a uint8 file (n = 80,000, 6.4 GB; 1.3x at --balloon 10) negated, saved as
    # u80k.pycauset by hand (random 0..199 values in 1000-row blocks of an .npy, then
    # pc.save(pc.load_npy(.., mmap_mode='c'))). -A needs int16: one bounds pass, one map pass.
    ub = "A = pc.load('u80k.pycauset'); A[0, 0]; N = A.shape[0]\n"
    out["unsigned_file"] = ({
        "sum(-uA)": (ub, "s = pc.sum(-A)", None),
        "-uA": (ub, "C = -A; C[0, 0]", None),
    }, 1)
    # Hunt round 4 (2026-12-20): questions of the 17 GB file not yet measured past the RAM.
    out["hunt4"] = ({
        "A[:,:N//2]@v": (big, "w = A[:, :N // 2] @ v[:N // 2]", None),
        "A[:N//2]@v": (big, "w = A[:N // 2] @ v", None),
        "A[::2,::2]@v": (big, "w = A[::2, ::2] @ v[::2]", None),
        "(2*A)@v": (big, "w = (2.0 * A) @ v", None),
        "(A-A.T)@v": (big, "w = (A - A.T) @ v", None),
        "v@A.T": (big, "w = v @ A.T", None),
        "norm(A)": (big, "s = pc.norm(A)", None),
        "max(A,axis=1)": (big, "s = pc.max(A, axis=1)", None),
        "sum(A*A)": (big, "s = pc.sum(A * A)", None),
        "count_nonzero(A)": (big, "s = pc.count_nonzero(A)", None),
        "trace(A)": (big, "s = pc.trace(A)", None),
        "diagonal(A)": (big, "s = pc.diagonal(A); s[0]", None),
        "A==A": (big, "s = pc.all(A == A)", None),
        "abs(A)": (big, "C = pc.abs(A); C[0, 0]", None),
        "A.astype(f32)": (big, "C = A.astype(pc.float32); C[0, 0]", None),
        "f32(A)@v": (big, "w = A.astype(pc.float32) @ v", None),
        "A[:N//2].copy()": (big, "C = A[:N // 2].copy(); C[0, 0]", None),
        "A.T[:N//2].copy()": (big, "C = A.T[:N // 2].copy(); C[0, 0]", None),
        "save(A.T)": (big, "pc.save(A.T, 'tmp_out.pycauset')", None),
        "save(A[:,:N//2])": (big, "pc.save(A[:, :N // 2], 'tmp_out.pycauset')", None),
        "mean(A,axis=0)": (big, "s = pc.mean(A, axis=0)", None),
        "A@A.T@v": (big, "w = A @ (A.T @ v)", None),
        "(A@A.T)@v": (big, "w = (A @ A.T) @ v", None),
    }, 1)
    # 528 (row 5): the same eigvalsh with wider blocks and a larger basis (the eigensolver's
    # block width is one setting, _set_eigen_block_width), so the passes over the 8.5 GB file can
    # be compared with row 5's (not default; one run each is 11-19 minutes on the cloud).
    out["eig_width"] = ({
        "eigvalsh_k4(S)[w4]": (f"S = pc.load('{sn}'); S[0, 0]; pc._native._set_eigen_block_width(4)\n",
                               "e = pc.eigvalsh(S, k=4)", None),  # the width below 8 GB stored
        "eigvalsh_k4(S)[w8,m128]": (f"S = pc.load('{sn}'); S[0, 0]; pc._native._set_eigen_block_width(8)\n",
                                    "e = pc.eigvalsh(S, k=4, m=128)", None),
        "eigvalsh_k4(S)[w16,m256]": (f"S = pc.load('{sn}'); S[0, 0]; pc._native._set_eigen_block_width(16)\n",
                                     "e = pc.eigvalsh(S, k=4, m=256)", None),
    }, 1)
    # A grid's product (blocks-ooc item 5): G @ G of a 2 x 2 grid whose leaves are windows of the
    # 7.2 GB n = 30,000 file, beside A @ A of the same file (the same flops, one product). Before:
    # each leaf window copied for each of its products, a tile a product and a tile a sum.
    g30 = ("A = pc.load('a30k.pycauset'); A[0, 0]; h = A.shape[0] // 2\n"
           "G = pc.BlockMatrix([[A[:h, :h], A[:h, h:]], [A[h:, :h], A[h:, h:]]])\n")
    out["grid_product"] = ({
        "G@G[30k]": (g30, "C = pc.materialize(G @ G); C[0, 0]", None),
        "A@A[30k]": (g30, "C = A @ A; C[0, 0]", None),
    }, 1)
    # Below RAM, no limit: eigvalsh(S, k=4) of a file-backed symmetric n = 30,000 (3.6 GB packed;
    # the hunt's 23 GB case on a 64 GB machine took twice as long after the memory plan).
    s30 = "S = pc.load('s30k.pycauset'); S[0, 0]\n"
    out["eig_below_ram"] = ({"eigvalsh_k4[30k]": (s30, "e = pc.eigvalsh(S, k=4)", None),
                             # The packed block product's width (PR 224's 16-wide block, PR 250's tiles).
                             **{f"eigvalsh_k4[30k,w{w}]": (s30 + f"pc._native._set_eigen_block_width({w})\n",
                                                          "e = pc.eigvalsh(S, k=4)", None) for w in (4, 16)}}, 1)
    # Hunt round 4's extra passes (catalog 552, 553, 501) on the 17 GB file: a lazy sum with a
    # transposed term, a window saved, a scaled view's product (A @ v for one pass).
    out["hunt4_fixes"] = ({
        "9:A@v": (big, "w = A @ v", None),
        "9:(A-A.T)@v": (big, "w = (A - A.T) @ v", None),
        "9:(2*A)@v": (big, "w = (2.0 * A) @ v", None),
        "7:save(A[:,:N//2])": (big, "pc.save(A[:, :N // 2], 'tmp_out.pycauset')", None),
    }, 1)
    # A14 (catalog 560): a view of the big file exported to NumPy (the array owns the written-out
    # values: one copy of the result in memory, not two); `asarray(A[0])` for the plain row.
    out["export_view"] = ({
        "asarray(A[:4000])": (big, "a = pc.to_numpy(A[:4000], allow_huge=True); a[0, 0]", None),
        "asarray((2*A)[:4000])": (big, "a = pc.to_numpy((2.0 * A)[:4000], allow_huge=True); a[0, 0]", None),
        "asarray(A[:,:2000])": (big, "a = pc.to_numpy(A[:, :2000], allow_huge=True); a[0, 0]", None),
    }, 1)
    # Hunt round 5 (2026-12-20): the packed symmetric 8.5 GB file (1.6x at --balloon 10), each kind
    # of question not yet asked of packed storage past the memory (S @ v for one pass).
    ps = f"S = pc.load('{sn}'); S[0, 0]; N = S.shape[0]\nv = pc.vector(rng.random(N))\n"
    out["hunt5_packed"] = ({
        "S@v": (ps, "w = S @ v", None),
        "sum(S)": (ps, "s = pc.sum(S)", None),
        "sum(S,axis=0)": (ps, "s = pc.sum(S, axis=0)", None),
        "sum(S,axis=1)": (ps, "s = pc.sum(S, axis=1)", None),
        "max(S,axis=0)": (ps, "s = pc.max(S, axis=0)", None),
        "argmax(S,axis=0)": (ps, "s = pc.argmax(S, axis=0)", None),
        "var(S,axis=0)": (ps, "s = pc.var(S, axis=0)", None),
        "min(S)": (ps, "s = pc.min(S)", None),
        "mean(S,axis=1)": (ps, "s = pc.mean(S, axis=1)", None),
        "std(S)": (ps, "s = pc.std(S)", None),
        "ptp(S)": (ps, "s = pc.ptp(S)", None),
        "argmax(S)": (ps, "s = pc.argmax(S)", None),
        "count_nonzero(S,axis=0)": (ps, "s = pc.count_nonzero(S, axis=0)", None),
        "norm(S)": (ps, "s = pc.norm(S)", None),
        "trace(S)": (ps, "s = pc.trace(S)", None),
        "diagonal(S)": (ps, "s = pc.diagonal(S); s[0]", None),
        "v@S": (ps, "w = v @ S", None),
        "S.T@v": (ps, "w = S.T @ v", None),
        "S@X4": (ps + "X = pc.matrix(rng.random((N, 4)))\n", "Y = S @ X; Y[0, 0]", None),
        "(2*S)@v": (ps, "w = (2.0 * S) @ v", None),
        "(S+S)@v": (ps, "w = (S + S) @ v", None),
        "sum(S*S)": (ps, "s = pc.sum(S * S)", None),
        "sum(abs(S))": (ps, "s = pc.sum(pc.abs(S))", None),
        "sum(S>1)": (ps, "s = pc.sum(S > 1.0)", None),
        "S[:N//2]@v": (ps, "w = S[:N // 2] @ v", None),
        "S[:,:N//2]@v": (ps, "w = S[:, :N // 2] @ v[:N // 2]", None),
        "S[N//2:,N//2:]@v": (ps, "w = S[N // 2:, N // 2:] @ v[N // 2:]", None),
        "asarray(S[:4000])": (ps, "a = np.asarray(S[:4000]); a[0, 0]", None),
        "S[:,5]": (ps, "c = np.asarray(S[:, 5]); c[0]", None),
        "tril(S)": (ps, "C = pc.tril(S); C[0, 0]", None),
        "save(S)": (ps, "pc.save(S, 'tmp_out.pycauset')", None),
        "S.astype(f32)": (ps, "C = S.astype(pc.float32); C[0, 0]", None),
        "S+1": (ps, "C = S + 1.0; C[0, 0]", None),
        "sum(S==S.T)": (ps, "s = pc.sum(S == S.T)", None),
    }, 1)
    # Hunt round 5: a random complex64 file of 12.8 GB (n = 40,000, 2.5x at --balloon 10; made by
    # hand through a .npy as c40k.pycauset); a float32 packed symmetric (s46k as float32, 4.2 GB:
    # 1.2x at --balloon 11.5).
    cz = ("A = pc.load('c40k.pycauset'); A[0, 0]; N = A.shape[0]\n"
          "v = pc.vector((rng.random(N) + 0j).astype(np.complex64))\n")
    out["hunt5_c64"] = ({
        "cA@v": (cz, "w = A @ v", None),
        "cA.T@v": (cz, "w = A.T @ v", None),
        "cA.H@v": (cz, "w = A.H @ v", None),
        "v@cA": (cz, "w = v @ A", None),
        "cA@v64": (cz + "u = pc.vector(rng.random(N))\n", "w = A @ u", None),
        "sum(cA)": (cz, "s = pc.sum(A)", None),
        "sum(cA,axis=0)": (cz, "s = pc.sum(A, axis=0)", None),
        "sum(cA.H,axis=0)": (cz, "s = pc.sum(A.H, axis=0)", None),
        "norm(cA)": (cz, "s = pc.norm(A)", None),
        "sum(abs(cA))": (cz, "s = pc.sum(pc.abs(A))", None),
        "abs(cA)": (cz, "C = pc.abs(A); C[0, 0]", None),
        "real(cA)": (cz, "C = pc.real(A); C[0, 0]", None),
        "cA.conj()@v": (cz, "w = A.conj() @ v", None),
        "cA@X4": (cz + "X = pc.matrix((rng.random((N, 4)) + 0j).astype(np.complex64))\n", "Y = A @ X; Y[0, 0]", None),
        "cA+cA.H": (cz, "C = A + A.H; C[0, 0]", None),
        "trace(cA)": (cz, "s = pc.trace(A)", None),
        "count_nonzero(cA)": (cz, "s = pc.count_nonzero(A)", None),
        "cA[:,:N//2]@v": (cz, "w = A[:, :N // 2] @ v[:N // 2]", None),
        "save(cA.T)": (cz, "pc.save(A.T, 'tmp_out.pycauset')", None),
        "cA*2j@v": (cz, "w = (A * 2j) @ v", None),
    }, 1)
    f32 = "S = pc.load('s46k_f32.pycauset'); S[0, 0]; N = S.shape[0]\nv = pc.vector(rng.random(N).astype(np.float32))\n"
    out["hunt5_f32"] = ({
        "S32@v": (f32, "w = S @ v", None),
        "eigvalsh_k4(S32)": (f32, "e = pc.eigvalsh(S, k=4)", None),
        "sum(S32,axis=0)": (f32, "s = pc.sum(S, axis=0)", None),
        "S32@v64": (f32 + "u = pc.vector(rng.random(N))\n", "w = S @ u", None),
        "S32.astype(f64)@v": (f32, "w = S.astype(pc.float64) @ v", None),
        "save(A.astype(f32))": (big, "pc.save(A.astype(pc.float32), 'tmp_out.pycauset')", None),
        "save(A.astype(c64))": (big, "pc.save(A.astype(pc.complex64), 'tmp_out.pycauset')", None),
    }, 1)
    # Hunt round 6: storage-tier float16 (dense, 4.2 GB, n = 46,000, made through a .npy) and a
    # packed int32 symmetric (s46k * 100 as int32, 4.2 GB); 1.2x at --balloon 11.5.
    h16 = ("H = pc.load('h46k.pycauset'); H[0, 0]; N = H.shape[0]\n"
           "v = pc.vector(rng.random(N).astype(np.float16))\n")
    i32 = ("S = pc.load('s46k_i32.pycauset'); S[0, 0]; N = S.shape[0]\n"
           "v = pc.vector(rng.integers(0, 3, N).astype(np.int32))\n")
    out["hunt6"] = ({
        "H16@v": (h16, "w = H @ v", None),
        "v@H16": (h16, "w = v @ H", None),
        "sum(H16)": (h16, "s = pc.sum(H)", None),
        "sum(H16,axis=0)": (h16, "s = pc.sum(H, axis=0)", None),
        "max(H16,axis=1)": (h16, "s = pc.max(H, axis=1)", None),
        "mean(H16)": (h16, "s = pc.mean(H)", None),
        "H16.T@v": (h16, "w = H.T @ v", None),
        "H16[:,:N//2]@v": (h16, "w = H[:, :N // 2] @ v[:N // 2]", None),
        "H16*2@v": (h16, "w = (H * 2) @ v", None),
        "count_nonzero(H16)": (h16, "s = pc.count_nonzero(H)", None),
        "I32@v": (i32, "w = S @ v", None),
        "sum(I32)": (i32, "s = pc.sum(S)", None),
        "sum(I32,axis=1)": (i32, "s = pc.sum(S, axis=1)", None),
        "max(I32,axis=0)": (i32, "s = pc.max(S, axis=0)", None),
        "argmax(I32,axis=1)": (i32, "s = pc.argmax(S, axis=1)", None),
        "argmax(I32)": (i32, "s = pc.argmax(S)", None),
        "I32*2@v": (i32, "w = (S * 2) @ v", None),
        "I32.T@v": (i32, "w = S.T @ v", None),
        "var(I32,axis=0)": (i32, "s = pc.var(S, axis=0)", None),
        "trace(I32)": (i32, "s = pc.trace(S)", None),
    }, 1)
    # Lane A (catalog 566, 571, 590): packed storage read by its stored rows, the 8.5 GB packed file
    # (1.6x at --balloon 10) and its uint16 copy (u16s46k.pycauset, 4.2 GB: made by hand,
    # save(S.astype(uint16))); random points of the 17 GB file.
    pu = "S = pc.load('u16s46k.pycauset'); S[0, 0]; N = S.shape[0]\nv = pc.vector(rng.random(N))\n"
    pts = big + "I = rng.integers(0, N, 20000); J = rng.integers(0, N, 20000)\n"
    out["packed_windows"] = ({
        "trace(S)": (ps, "s = pc.trace(S)", None),
        "diagonal(S)": (ps, "s = pc.diagonal(S); s[0]", None),
        "S[N//2:,N//2:]": (ps, "W = S[N // 2:, N // 2:]; W[0, 0]", None),
        "S[N//2:,N//2:]@v": (ps, "w = S[N // 2:, N // 2:] @ v[N // 2:]", None),
        "S[:,:N//2]@v": (ps, "w = S[:, :N // 2] @ v[:N // 2]", None),
        "S[:N//2]@v": (ps, "w = S[:N // 2] @ v", None),
        "v@S[:,:N//2]": (ps, "w = v @ S[:, :N // 2]", None),
        "u16:S[N//2:,N//2:]@v": (pu, "w = S[N // 2:, N // 2:] @ v[N // 2:]", None),
        "A[I,J]": (pts, "p = A[I, J]; p[0]", None),
    }, 1)
    # Hunt round 7: a packed complex64 Hermitian (4.1 GB, n = 32,000), a packed int8 symmetric (4.2 GB,
    # n = 92,000) and a packed uint16 symmetric (4.2 GB, n = 65,000), each made as A + A.H / A + A.T of a
    # random .npy; 1.2x at --balloon 11.5.
    hc = ("H = pc.load('h32k_c64.pycauset'); H[0, 0]; N = H.shape[0]\n"
          "v = pc.vector((rng.random(N) + 1j * rng.random(N)).astype(np.complex64))\n")
    i8 = ("S = pc.load('s92k_i8.pycauset'); S[0, 0]; N = S.shape[0]\n"
          "v = pc.vector(rng.integers(0, 3, N).astype(np.int8))\n")
    u16 = ("S = pc.load('s65k_u16.pycauset'); S[0, 0]; N = S.shape[0]\n"
           "v = pc.vector(rng.integers(0, 3, N).astype(np.uint16))\n")
    out["hunt7"] = ({
        "Hc@v": (hc, "w = H @ v", None),
        "v@Hc": (hc, "w = v @ H", None),
        "Hc.T@v": (hc, "w = H.T @ v", None),
        "Hc.conj()@v": (hc, "w = H.conj() @ v", None),
        "sum(Hc)": (hc, "s = pc.sum(H)", None),
        "sum(Hc,axis=0)": (hc, "s = pc.sum(H, axis=0)", None),
        "sum(abs(Hc),axis=1)": (hc, "s = pc.sum(pc.abs(H), axis=1)", None),
        "norm(Hc)": (hc, "s = pc.norm(H)", None),
        "trace(Hc)": (hc, "s = pc.trace(H)", None),
        "real(Hc)@v": (hc, "w = pc.real(H) @ pc.real(v)", None),
        "(Hc*2j)@v": (hc, "w = (H * 2j) @ v", None),
        "eigvalsh_k4(Hc)": (hc, "e = pc.eigvalsh(H, k=4)", None),
        "I8@v": (i8, "w = S @ v", None),
        "v@I8": (i8, "w = v @ S", None),
        "sum(I8)": (i8, "s = pc.sum(S)", None),
        "sum(I8,axis=0)": (i8, "s = pc.sum(S, axis=0)", None),
        "max(I8,axis=1)": (i8, "s = pc.max(S, axis=1)", None),
        "argmin(I8,axis=0)": (i8, "s = pc.argmin(S, axis=0)", None),
        "mean(I8)": (i8, "s = pc.mean(S)", None),
        "count_nonzero(I8)": (i8, "s = pc.count_nonzero(S)", None),
        "I8@v64": (i8 + "u = pc.vector(rng.random(N))\n", "w = S @ u", None),
        "U16@v": (u16, "w = S @ v", None),
        "sum(U16,axis=1)": (u16, "s = pc.sum(S, axis=1)", None),
        "max(U16)": (u16, "s = pc.max(S)", None),
        "var(U16,axis=0)": (u16, "s = pc.var(S, axis=0)", None),
        "U16.T@v": (u16, "w = S.T @ v", None),
    }, 1)
    out["hunt7b"] = ({
        "Hc[:N//2]@v": (hc, "w = H[:N // 2] @ v", None),
        "Hc[:,:N//2]@v": (hc, "w = H[:, :N // 2] @ v[:N // 2]", None),
        "diagonal(Hc)": (hc, "s = pc.diagonal(H); s[0]", None),
        "Hc.H@v": (hc, "w = H.H @ v", None),
        "Hc@X4": (hc + "X = pc.matrix((rng.random((N, 4)) + 0j).astype(np.complex64))\n", "Y = H @ X; Y[0, 0]", None),
        "save(Hc)": (hc, "pc.save(H, 'tmp_out.pycauset')", None),
        "Hc.astype(c128)@v": (hc, "w = H.astype(pc.complex128) @ v", None),
        "max(abs(Hc))": (hc, "s = pc.max(pc.abs(H))", None),
        "I8.astype(f32)@v": (i8 + "u = pc.vector(rng.random(N).astype(np.float32))\n",
                             "w = S.astype(pc.float32) @ u", None),
        "I8[:N//2]@v": (i8, "w = S[:N // 2] @ v", None),
        "sum(I8>10)": (i8, "s = pc.sum(S > 10)", None),
        "(I8+I8)@v": (i8, "w = (S + S) @ v", None),
        "argmax(I8)": (i8, "s = pc.argmax(S)", None),
        "std(I8,axis=1)": (i8, "s = pc.std(S, axis=1)", None),
        "save(I8)": (i8, "pc.save(S, 'tmp_out.pycauset')", None),
        "eigvalsh_k4(I8)": (i8, "e = pc.eigvalsh(S, k=4)", None),
        "ptp(U16,axis=0)": (u16, "s = pc.ptp(S, axis=0)", None),
        "U16@X4": (u16 + "X = pc.matrix(rng.random((N, 4)))\n", "Y = S @ X; Y[0, 0]", None),
        "sum(U16*U16)": (u16, "s = pc.sum(S * S)", None),
        "U16[N//2:,N//2:]@v": (u16, "w = S[N // 2:, N // 2:] @ v[N // 2:]", None),
    }, 1)
    # Catalog 586 (a comparison of a packed file reduced: over 150 s, 134 GB read) beside its fix's
    # other users (a mirrored bool result of two symmetric operands).
    out["hunt7_compare"] = ({
        "sum(I8>10)": (i8, "s = pc.sum(S > 10)", None),
        "I8>10": (i8, "C = S > 10; C[0, 0]", None),
        "sum(I8==I8)": (i8, "s = pc.sum(S == S)", None),
        "sum(U16<20)": (u16, "s = pc.sum(S < 20)", None),
    }, 1)
    # Hunt round 8: a packed float64 antisymmetric (4.2 GB, n = 32,400, A - A.T), a packed float16
    # symmetric (4.2 GB, n = 65,000), the uint16 one above, and a Gram product whose dense result
    # (4.2 GB) is past the memory (its lower triangle mirrored in place); 1.2x at --balloon 11.5.
    an = ("A = pc.load('a32k_f64.pycauset'); A[0, 1]; N = A.shape[0]\n"
          "v = pc.vector(rng.random(N))\n")
    f16 = ("S = pc.load('s65k_f16.pycauset'); S[0, 0]; N = S.shape[0]\n"
           "v = pc.vector(rng.random(N).astype(np.float16))\n")
    gram = "X = pc.matrix(rng.random((23000, 64)))\n"
    out["hunt8"] = ({
        "An@v": (an, "w = A @ v", None),
        "v@An": (an, "w = v @ A", None),
        "An.T@v": (an, "w = A.T @ v", None),
        "sum(An,axis=0)": (an, "s = pc.sum(A, axis=0)", None),
        "max(An,axis=1)": (an, "s = pc.max(A, axis=1)", None),
        "norm(An)": (an, "s = pc.norm(A)", None),
        "abs(An)@v": (an, "w = pc.abs(A) @ v", None),
        "sum(An>0)": (an, "s = pc.sum(A > 0)", None),
        "An[:N//2]@v": (an, "w = A[:N // 2] @ v", None),
        "save(An)": (an, "pc.save(A, 'tmp_out.pycauset')", None),
        "F16@v": (f16, "w = S @ v", None),
        "sum(F16)": (f16, "s = pc.sum(S)", None),
        "sum(F16,axis=0)": (f16, "s = pc.sum(S, axis=0)", None),
        "max(F16)": (f16, "s = pc.max(S)", None),
        "sum(F16>0)": (f16, "s = pc.sum(S > 0)", None),
        "F16.astype(f32)@v": (f16 + "u = pc.vector(rng.random(N).astype(np.float32))\n",
                              "w = S.astype(pc.float32) @ u", None),
        "save(F16)": (f16, "pc.save(S, 'tmp_out.pycauset')", None),
        "U16[N//2:,N//2:]@v": (u16, "w = S[N // 2:, N // 2:] @ v[N // 2:]", None),
        "Gram(X@X.T)": (gram, "G = X @ X.T; G[0, 0]", None),
        "sum(X@X.T)": (gram, "s = pc.sum(X @ X.T)", None),
    }, 1)
    # Hunt round 9: a packed bool symmetric (4.2 GB, n = 92,000: symmetric(S > 50) of the int8 one),
    # float16 windows and the antisymmetric comparisons; 1.2x at --balloon 11.5.
    bl = ("B = pc.load('b92k_bool.pycauset'); B[0, 0]; N = B.shape[0]\n"
          "v = pc.vector(rng.random(N))\n")
    out["hunt9"] = ({
        "B@v": (bl, "w = B @ v", None),
        "sum(B)": (bl, "s = pc.sum(B)", None),
        "sum(B,axis=1)": (bl, "s = pc.sum(B, axis=1)", None),
        "~B": (bl, "C = ~B; C[0, 0]", None),
        "sum(B&B)": (bl, "s = pc.sum(B & B)", None),
        "B.astype(f32)@v": (bl + "u = pc.vector(rng.random(N).astype(np.float32))\n",
                            "w = B.astype(pc.float32) @ u", None),
        "save(B)": (bl, "pc.save(B, 'tmp_out.pycauset')", None),
        "F16[:N//2]@v": (f16, "w = S[:N // 2] @ v", None),
        "F16[N//2:,N//2:]@v": (f16, "w = S[N // 2:, N // 2:] @ v[N // 2:]", None),
        "sum(F16[:N//2],axis=1)": (f16, "s = pc.sum(S[:N // 2], axis=1)", None),
        "An>0": (an, "C = A > 0; C[0, 0]", None),
        "(An>0)@v": (an, "w = (A > 0) @ v", None),
        "An*An": (an, "C = A * A; C[0, 0]", None),
    }, 1)
    # Round 9b: a packed float32 upper triangle (4.2 GB, n = 46,000, triu of a random file) and a
    # packed complex64 skew-Hermitian (4.2 GB, n = 32,500, A - A.H); 1.2x at --balloon 11.5.
    tr = ("T = pc.load('t46k_f32.pycauset'); T[0, 0]; N = T.shape[0]\n"
          "v = pc.vector(rng.random(N).astype(np.float32))\n")
    sk = ("K = pc.load('k32k_c64.pycauset'); K[0, 1]; N = K.shape[0]\n"
          "z = pc.vector((rng.random(N) + 1j * rng.random(N)).astype(np.complex64))\n")
    out["hunt9b"] = ({
        "T@v": (tr, "w = T @ v", None),
        "v@T": (tr, "w = v @ T", None),
        "T.T@v": (tr, "w = T.T @ v", None),
        "T@v64": (tr + "u = pc.vector(rng.random(N))\n", "w = T @ u", None),
        "(T*2)@v": (tr, "w = (T * 2) @ v", None),
        "sum(T,axis=0)": (tr, "s = pc.sum(T, axis=0)", None),
        "max(T,axis=1)": (tr, "s = pc.max(T, axis=1)", None),
        "sum(T>0.5)": (tr, "s = pc.sum(T > 0.5)", None),
        "T[:N//2]@v": (tr, "w = T[:N // 2] @ v", None),
        "solve_triangular(T)": (tr, "w = pc.solve_triangular(T, v)", None),
        "solve_triangular(T.T)": (tr, "w = pc.solve_triangular(T.T, v)", None),
        "save(T)": (tr, "pc.save(T, 'tmp_out.pycauset')", None),
        "K@z": (sk, "w = K @ z", None),
        "z@K": (sk, "w = z @ K", None),
        "K.H@z": (sk, "w = K.H @ z", None),
        "sum(K,axis=1)": (sk, "s = pc.sum(K, axis=1)", None),
        "(K*1j)@z": (sk, "w = (K * 1j) @ z", None),
        "max(abs(K))": (sk, "s = pc.max(pc.abs(K))", None),
        "sum(K+K.H)": (sk, "s = pc.sum(K + K.H)", None),
        "save(K)": (sk, "pc.save(K, 'tmp_out.pycauset')", None),
    }, 1)
    # Round 10: the packed float32 triangle again and a packed float32 symmetric (4.2 GB, n = 46,000,
    # A + A.T); diagonal readers, norms, statistics along axes, thin products; 1.2x at --balloon 11.5.
    sy = ("S = pc.load('s46k_f32.pycauset'); S[0, 0]; N = S.shape[0]\n"
          "v = pc.vector(rng.random(N).astype(np.float32))\n")
    thin = "X = pc.matrix(rng.random((N, 8)).astype(np.float32))\n"
    out["hunt10"] = ({
        "det(T)": (tr, "d = pc.det(T)", None),
        "slogdet(T)": (tr, "d = pc.slogdet(T)", None),
        "trace(T)": (tr, "d = pc.trace(T)", None),
        "diagonal(T)": (tr, "d = pc.diagonal(T); d[0]", None),
        "diagonal(T,5)": (tr, "d = pc.diagonal(T, 5); d[0]", None),
        "T@X8": (tr + thin, "Y = T @ X; Y[0, 0]", None),
        "T.T@X8": (tr + thin, "Y = T.T @ X; Y[0, 0]", None),
        "solve_triangular(T,X8)": (tr + thin, "Y = pc.solve_triangular(T, X); Y[0, 0]", None),
        "norm(T)": (tr, "d = pc.norm(T)", None),
        "norm(T,1)": (tr, "d = pc.norm(T, 1)", None),
        "norm(T,inf)": (tr, "d = pc.norm(T, np.inf)", None),
        "mean(T,axis=0)": (tr, "d = pc.mean(T, axis=0)", None),
        "std(T,axis=1)": (tr, "d = pc.std(T, axis=1)", None),
        "argmax(T,axis=1)": (tr, "d = pc.argmax(T, axis=1)", None),
        "count_nonzero(T,axis=0)": (tr, "d = pc.count_nonzero(T, axis=0)", None),
        "sum(clip(T,0,.5))": (tr, "d = pc.sum(pc.clip(T, 0, 0.5))", None),
        "clip(T,0,.5)": (tr, "C = pc.clip(T, 0, 0.5); C[0, 0]", None),
        "abs(T)": (tr, "C = pc.abs(T); C[0, 0]", None),
        "minimum(T,.5)": (tr, "C = pc.minimum(T, 0.5); C[0, 0]", None),
        "T+T": (tr, "C = T + T; C[0, 0]", None),
        "S+S": (sy, "C = S + S; C[0, 0]", None),
        "abs(S)": (sy, "C = pc.abs(S); C[0, 0]", None),
        "trace(S)": (sy, "d = pc.trace(S)", None),
        "norm(S,1)": (sy, "d = pc.norm(S, 1)", None),
        "std(S,axis=0)": (sy, "d = pc.std(S, axis=0)", None),
        "var(S)": (sy, "d = pc.var(S)", None),
        "argmax(S,axis=0)": (sy, "d = pc.argmax(S, axis=0)", None),
        "count_nonzero(S>1)": (sy, "d = pc.count_nonzero(S > 1)", None),
        "where(S>1,S,0)@v": (sy, "w = pc.where(S > 1, S, 0) @ v", None),
    }, 1)
    # Round 11: written results and products of the packed files above (float32 triangle and
    # symmetric, 4.2 GB, n = 46,000) and of a packed int8 / float16 / bool symmetric and a complex64
    # Hermitian (the 4.2 GB kind of each), past the memory at --balloon 11.5 (13.35 GiB cgroup).
    i8b = "S = pc.load('s92k_i8.pycauset'); S[0, 0]; N = S.shape[0]\n"
    f16b = "S = pc.load('s65k_f16.pycauset'); S[0, 0]; N = S.shape[0]\n"
    bb = "B = pc.load('s92k_b.pycauset'); B[0, 0]; N = B.shape[0]\n"
    hb = ("H = pc.load('h32k_c64.pycauset'); H[0, 0]; N = H.shape[0]\n"
          "z = pc.vector((rng.random(N) + 1j * rng.random(N)).astype(np.complex64))\n")
    out["hunt11"] = ({
        "T@v": (tr, "w = T @ v", None),
        "I8+I8": (i8b, "C = S + S; C[0, 0]", None),
        "I8*2": (i8b, "C = S * 2; C[0, 0]", None),
        "F16+F16": (f16b, "C = S + S; C[0, 0]", None),
        "B&B": (bb, "C = B & B; C[0, 0]", None),
        "~B": (bb, "C = ~B; C[0, 0]", None),
        "where(S>1,S,0)": (sy, "C = pc.where(S > 1, S, 0); C[0, 0]", None),
        "S.astype(f64)": (sy, "C = S.astype(np.float64); C[0, 0]", None),
        "save(S.astype(f64))": (sy, "pc.save(S.astype(np.float64), 'tmp_out.pycauset')", None),
        "H@X4": (hb + "X = pc.matrix((rng.random((N, 4)) + 0j).astype(np.complex64))\n", "Y = H @ X; Y[0, 0]", None),
        "H+H": (hb, "C = H + H; C[0, 0]", None),
        "triu(S)": (sy, "C = pc.triu(S); C[0, 0]", None),
        "tril(T.T)": (tr, "C = pc.tril(T.T); C[0, 0]", None),
        "T.T+T.T": (tr, "C = T.T + T.T; C[0, 0]", None),
        "T*v": (tr, "C = T * v; C[0, 0]", None),
        "S-S.T": (sy, "C = S - S.T; C[0, 0]", None),
        "maximum(S,S.T)": (sy, "C = pc.maximum(S, S.T); C[0, 0]", None),
        "round(T)": (tr, "C = pc.round(T); C[0, 0]", None),
        "T==T": (tr, "C = T == T; C[0, 0]", None),
        "sum(T==T)": (tr, "d = pc.sum(T == T)", None),
        "save_npy(T)": (tr, "pc.save_npy(T, 'tmp_out.npy')", None),
        "T[::2,::2]": (tr, "C = T[::2, ::2]; C[0, 0]", None),
        "flip(T)": (tr, "C = pc.flip(T); C[0, 0]", None),
        "T+1": (tr, "C = T + 1; C[0, 0]", None),
        "T+S": (tr + "S = pc.load('s46k_f32.pycauset'); S[0, 0]\n", "C = T + S; C[0, 0]", None),
    }, 1)
    # Round 12: a dense float32 file (n = 46,000, 8.5 GB) read by mirror tiles, and operations not
    # yet measured on the packed float32 files above, past the memory at --balloon 11.5.
    a32 = "A = pc.load('a46k_f32.pycauset'); A[0, 0]; N = A.shape[0]\n"
    out["hunt12"] = ({
        "A.T.copy()": (a32, "C = A.T.copy(); C[0, 0]", None),
        "A+A.T": (a32, "C = A + A.T; C[0, 0]", None),
        "flip(S)": (sy, "C = pc.flip(S); C[0, 0]", None),
        "S[::-1]": (sy, "C = S[::-1]; C[0, 0]", None),
        "concat(S,S)": (sy, "C = pc.concatenate([S[:8000], S[:8000]]); C[0, 0]", None),
        "cholesky(S+dI)": (sy, "C = pc.cholesky(S + N * pc.identity(N)); C[0, 0]", None),
        "S@X4": (sy + "X = pc.matrix(rng.random((N, 4)).astype(np.float32))\n", "Y = S @ X; Y[0, 0]", None),
        "T.T@X4": (tr + "X = pc.matrix(rng.random((N, 4)).astype(np.float32))\n", "Y = T.T @ X; Y[0, 0]", None),
        "S.T@v": (sy + "v = pc.vector(rng.random(N).astype(np.float32))\n", "w = S.T @ v", None),
        "argmax(S,0)": (sy, "d = pc.argmax(S, axis=0)", None),
        "flip(B)": (bb, "C = pc.flip(B); C[0, 0]", None),
        "flip(I8)": (i8b, "C = pc.flip(S); C[0, 0]", None),
    }, 1)
    # Round 13 (catalog 602): fancy selections of the packed float32 symmetric (4.2 GB, n = 46,000)
    # in any order, past the memory at --balloon 11.5: a random row order, 2,000 random rows (sorted
    # and not), the same of columns; rows of the bool symmetric (4.2 GB, n = 92,000) too.
    pk = ("p = rng.permutation(N); k = rng.choice(N, 2000, replace=False); ks = np.sort(k)\n")
    out["hunt13"] = ({
        "S[perm]": (sy + pk, "C = S[p]; C[0, 0]", None),
        "S[2000 rows]": (sy + pk, "C = S[k]; C[0, 0]", None),
        "S[2000 sorted rows]": (sy + pk, "C = S[ks]; C[0, 0]", None),
        "S[:,perm]": (sy + pk, "C = S[:, p]; C[0, 0]", None),
        "S[:,2000 cols]": (sy + pk, "C = S[:, k]; C[0, 0]", None),
        "B[perm]": (bb + pk, "C = B[p]; C[0, 0]", None),
        "B[2000 rows]": (bb + pk, "C = B[k]; C[0, 0]", None),
    }, 1)
    # Round 13b: other readers of the same file not yet measured past the memory.
    out["hunt13b"] = ({
        "save_npy(S)": (sy, "pc.save_npy(S, 'tmp_out.npy')", None),
        "tril(S)": (sy, "C = pc.tril(S); C[0, 0]", None),
        "triu(S,1)": (sy, "C = pc.triu(S, 1); C[0, 0]", None),
        "clip(S,0,1)": (sy, "C = pc.clip(S, 0.2, 1.5); C[0, 0]", None),
        "S[::3]": (sy, "C = S[::3]; C[0, 0]", None),
        "S[:,::3]": (sy, "C = S[:, ::3]; C[0, 0]", None),
        "diagonal(S,5)": (sy, "d = pc.diagonal(S, 5)", None),
        "S[1::2,::2]": (sy, "C = S[1::2, ::2]; C[0, 0]", None),
    }, 1)
    # Lane A (catalog 591, 592): packed storage the packed kernel reads converted, past the memory
    # at --balloon 13 (2 GB files, about 1.2x what is left): a float16 symmetric n = 46,000 and a
    # bool symmetric n = 64,000, each A + A.T / A | A.T of a random .npy in 1000-row blocks, saved.
    # (Its complex32 Hermitian cases went with complex32, 2026-12-22.)
    f16 = ("S = pc.load('s46k_f16.pycauset'); S[0, 0]; N = S.shape[0]\n"
           "v = pc.vector(rng.random(N).astype(np.float32))\n")
    bs = "B = pc.load('s64k_b.pycauset'); B[0, 0]; N = B.shape[0]\nv = pc.vector(rng.random(N))\n"
    out["packed_converted"] = ({
        "F16@v32": (f16, "w = S @ v", None),
        "v32@F16": (f16, "w = v @ S", None),
        "B@v": (bs, "w = B @ v", None),
        "B@v32": (bs + "u = pc.vector(rng.random(N).astype(np.float32))\n", "w = B @ u", None),
        "sum(B)": (bs, "s = pc.sum(B)", None),
    }, 1)
    # Lane A (catalog 587): an integer packed file times an integer vector, the value bounds measured
    # on the product's read; int8 symmetric n = 64,000 and uint16 n = 46,000 (2 GB, --balloon 13).
    i8 = ("S = pc.load('s64k_i8.pycauset'); S[0, 0]; N = S.shape[0]\n"
          "v = pc.vector(rng.integers(0, 3, N).astype(np.int8)); pc.max(v)\n")
    u16 = ("S = pc.load('s46k_u16.pycauset'); S[0, 0]; N = S.shape[0]\n"
           "v = pc.vector(rng.integers(0, 3, N).astype(np.uint16)); pc.max(v)\n")
    out["packed_int"] = ({
        "I8@v": (i8, "w = S @ v", None),
        "v@I8": (i8, "w = v @ S", None),
        "I8@v64": (i8 + "u = pc.vector(rng.random(N))\n", "w = S @ u", None),
        "U16@v": (u16, "w = S @ v", None),
        "U16.T@v": (u16, "w = S.T @ v", None),
        "sum(U16)": (u16, "s = pc.sum(S)", None),
    }, 1)
    # Lane A (catalog 572, 573): thin products and a reduced comparison of packed files (the
    # files above and a float64 symmetric n = 23,000, 2.1 GB, A + A.T of a random .npy).
    f64 = "S = pc.load('s23k_f64.pycauset'); S[0, 0]; N = S.shape[0]\nv = pc.vector(rng.random(N))\n"
    x4 = "X = pc.matrix(rng.random((N, 4)))\n"
    out["packed_thin"] = ({
        "F64@v": (f64, "w = S @ v", None),
        "F64@X4": (f64 + x4, "Y = S @ X; Y[0, 0]", None),
        "F64@X16": (f64 + "X = pc.matrix(rng.random((N, 16)))\n", "Y = S @ X; Y[0, 0]", None),
        "sum(F64>1)": (f64, "s = pc.sum(S > 1)", None),
        "U16@X4": (u16 + x4, "Y = S @ X; Y[0, 0]", None),
        "I8@X4": (i8 + x4, "Y = S @ X; Y[0, 0]", None),
    }, 1)
    # Lane A (catalog 574): element-wise results of packed files consumed whole (a product, a
    # reduction) and a scaled view's product; the float64, bool and int8 files above (--balloon 13).
    out["packed_lazy"] = ({
        "F64@v": (f64, "w = S @ v", None),
        "(2*F64)@v": (f64, "w = (2.0 * S) @ v", None),
        "v@(2*F64)": (f64, "w = v @ (2.0 * S)", None),
        "(F64+F64)@v": (f64, "w = (S + S) @ v", None),
        "sum(F64*F64)": (f64, "s = pc.sum(S * S)", None),
        "sum(abs(F64))": (f64, "s = pc.sum(pc.abs(S))", None),
        "max(abs(F64))": (f64, "s = pc.max(pc.abs(S))", None),
        "abs(F64)@v": (f64, "w = pc.abs(S) @ v", None),
        "sum(B&B)": (bs, "s = pc.sum(B & B)", None),
        "(I8+I8)@v": (i8, "w = (S + S) @ v", None),
        "(I8+I8)@v64": (i8 + "u = pc.vector(rng.random(N))\n", "w = (S + S) @ u", None),
        "sum(I8*I8)": (i8, "s = pc.sum(S * S)", None),
    }, 1)
    # Lane A (catalog 576): conversions of packed files consumed whole (a product, a reduction, a
    # save): a float32 symmetric n = 32,000, the float16 n = 46,000 and int8 n = 64,000 files
    # above and a complex64 Hermitian n = 23,000, each 2 GB, A + A.T / A + A.H of a random .npy
    # in 1000-row blocks (int8 0..49), saved (--balloon 13).
    s32 = "S = pc.load('s32k_f32.pycauset'); S[0, 0]; N = S.shape[0]\nv = pc.vector(rng.random(N))\n"
    f16c = ("S = pc.load('s46k_f16.pycauset'); S[0, 0]; N = S.shape[0]\n"
            "v = pc.vector(rng.random(N)); u = pc.vector(rng.random(N).astype(np.float32))\n")
    i8c = "S = pc.load('s64k_i8.pycauset'); S[0, 0]; N = S.shape[0]\nv = pc.vector(rng.random(N))\n"
    h64 = ("H = pc.load('h23k_c64.pycauset'); H[0, 0]; N = H.shape[0]\n"
           "z = pc.vector(rng.random(N) + 1j * rng.random(N))\n")
    out["packed_cast"] = ({
        "S32.astype(f64)@v": (s32, "w = S.astype(np.float64) @ v", None),
        "sum(S32.astype(f64))": (s32, "s = pc.sum(S.astype(np.float64))", None),
        "F16.astype(f64)@v": (f16c, "w = S.astype(np.float64) @ v", None),
        "F16.astype(f32)@u": (f16c, "w = S.astype(np.float32) @ u", None),
        "I8.astype(f64)@v": (i8c, "w = S.astype(np.float64) @ v", None),
        "H64.astype(c128)@z": (h64, "w = H.astype(np.complex128) @ z", None),
        "save(S32.astype(f64))": (s32, "pc.save(S.astype(np.float64), 'tmp_out.pycauset')", None),
    }, 1)
    # Lane A (catalog 577): a dense file's view under a factor its values round to (complex64 x 2j,
    # float32 x 3) times a vector; a complex64 n = 16,000 and a float32 n = 23,000, each 2 GB,
    # random .npy in 1000-row blocks, saved (--balloon 12.5).
    c64 = ("A = pc.load('d16k_c64.pycauset'); A[0, 0]; N = A.shape[0]\n"
           "z = pc.vector((rng.random(N) + 1j * rng.random(N)).astype(np.complex64))\n")
    f32 = ("A = pc.load('d23k_f32.pycauset'); A[0, 0]; N = A.shape[0]\n"
           "v = pc.vector(rng.random(N).astype(np.float32))\n")
    out["dense_scaled"] = ({
        "C64@z": (c64, "w = A @ z", None),
        "(C64*2j)@z": (c64, "w = (A * 2j) @ z", None),
        "(C64*3)@z": (c64, "w = (A * 3) @ z", None),
        "z@(C64*2j)": (c64, "w = z @ (A * 2j)", None),
        "(C64.conj()*(1+1j))@z": (c64, "w = (A.conj() * (1 + 1j)) @ z", None),
        "F32@v": (f32, "w = A @ v", None),
        "(F32*3)@v": (f32, "w = (A * 3) @ v", None),
        "(F32*3)@v,twice": (f32, "w = (A * 3) @ v; w = (A * 3) @ v", None),
        "v@(F32*3)": (f32, "w = v @ (A * 3)", None),
    }, 1)
    # Lane A (catalog 583, 584): the hunt round 6 float16 file (h46k, 4.2 GB) transposed and scaled
    # times a vector; 1.1x at --balloon 11.5.
    out["dense_half"] = ({
        "H16@v": (h16, "w = H @ v", None),
        "v@H16": (h16, "w = v @ H", None),
        "H16.T@v": (h16, "w = H.T @ v", None),
        "(H16*2)@v": (h16, "w = (H * 2) @ v", None),
        "v@(H16*2)": (h16, "w = v @ (H * 2)", None),
    }, 1)
    # Lane A (catalog 578): the complex64 file above's mirror sums (the Hermitian ones read it three
    # times: their class's finite-diagonal check an element at a time, twice); --balloon 12.5.
    # Lane D (the access planner, math/Access.hpp): a dense float32 file read transposed and an
    # antisymmetric float32 one (K = A - A.T, 4.2 GB packed) into dense results, past the memory
    # (--balloon 11.5 on a 15 GB machine). Files: a46k_f32 and k46k_f32 in --dir.
    k32 = "K = pc.load('k46k_f32.pycauset'); K[0, 1]; N = K.shape[0]\n"
    out["planner"] = ({
        "A.T.copy()": (a32, "C = A.T.copy(); C[0, 0]", None),
        "A.T+1": (a32, "C = A.T + 1; C[0, 0]", None),
        "K+1": (k32, "C = K + 1; C[0, 0]", None),
        "sqrt(K)": (k32, "C = pc.sqrt(K); C[0, 0]", None),
    }, 1)
    # The prover (PR 377: a file's bands as tall as its runs ask): a dense int8 file (n = 80,000,
    # 6.4 GB) read transposed past the memory (--balloon 10 on a 15 GB machine). One value a band
    # row of each stored row: bands of 512-838 rows are runs under a page, every band reading every
    # page. File: a80k_i8 in --dir. With the scorecard's row 4 for the 8-byte runs.
    i8 = "A = pc.load('a80k_i8.pycauset'); A[0, 0]; N = A.shape[0]\n"
    out["file_bands"] = ({
        "I8.T.copy()[80k]": (i8, "C = A.T.copy(); C[0, 0]", None),
        "I8.T.astype(int16)[80k]": (i8, "C = A.T.astype(pc.int16); C[0, 0]", None),
        "max(I8.T,axis=1)[80k]": (i8, "s = pc.max(A.T, axis=1)", None),
        "4:A.T.copy()": (big, "C = A.T.copy(); C[0, 0]", None),
        "4:A+A.T": (big, "C = A + A.T; C[0, 0]", None),
    }, 1)
    # Catalog 487: a transposed scaled integer copy (`pack_as(A.T * k, "dense")` of a rectangular
    # int8 matrix) is one read and one write, in RAM (n = 16,000, 256 MB) and past the memory
    # (a80k_i8, 6.4 GB at --balloon 10); the atlas marked it written out first by the copy's trace name.
    r8 = "A = pc.asarray(rng.integers(-100, 100, (16000, 16003), dtype=np.int8)); A[0, 0]; N = A.shape[0]\n"
    out["transposed_copy"] = ({
        "pack_as(I8[:,:N-3].T*2)[16k,ram]": (r8, "C = pc._native._pack_as(A[:, :N - 3].T * 2, 'dense', False)\n"
                                                 "C[0, 0]", None),
        "I8[:,:N-3].T.copy()[16k,ram]": (r8, "C = A[:, :N - 3].T.copy(); C[0, 0]", None),
        "pack_as(I8[:,:N-3].T*2)[80k]": (i8, "C = pc._native._pack_as(A[:, :N - 3].T * 2, 'dense', False)\n"
                                             "C[0, 0]", None),
        "I8[:,:N-3].T.copy()[80k]": (i8, "C = A[:, :N - 3].T.copy(); C[0, 0]", None),
        "I8[:,:N-3].T*2[80k]": (i8, "C = A[:, :N - 3].T * 2; C[0, 0]", None),
        "I8.T*2[80k]": (i8, "C = A.T * 2; C[0, 0]", None),
        "copy(I8.T*2)[80k]": (i8 + "B = A.T * 2; B[0, 0]\n", "C = B.copy(); C[0, 0]", None),
    }, 1)
    # Catalog 712: A.T.copy() of a tall float32 file under set_memory_limit (the bands' floor went
    # past the limit). EXTRA is the peak growth of the anonymous memory (RssAnon) during the copy, in MB.
    tall = ("import threading, time\n"
            "def _anon():\n"
            "    return [int(l.split()[1]) >> 10 for l in open('/proc/self/status') if l.startswith('RssAnon')][0]\n"
            "def _tall(rows, cols, lim):\n"
            "    pc.set_memory_limit(lim << 20)\n"
            "    A = pc.zeros((rows, cols), dtype='float32'); ch = (4 << 20) // (cols * 4)\n"
            "    for i0 in range(0, rows, ch):\n"
            "        A[i0:i0 + ch, :] = pc.matrix(rng.standard_normal((min(ch, rows - i0), cols)).astype(np.float32))\n"
            "    return A\n"
            "def _anon_watch():\n"
            "    base, peak, stop = _anon(), [0], []\n"
            "    def run():\n"
            "        while not stop:\n"
            "            peak[0] = max(peak[0], _anon() - base); time.sleep(0.002)\n"
            "    t = threading.Thread(target=run); t.start()\n"
            "    return lambda: (stop.append(1), t.join(), f'anon peak +{peak[0]} MB')[2]\n")
    out["limit_transpose"] = ({
        f"A.T.copy()[{r // 1000}k x 1k, {lim} MB limit]":
            (tall + f"A = _tall({r}, 1000, {lim}); import gc; gc.collect(); _done = _anon_watch()\n",
             "C = A.T.copy(); C[0, 0]; EXTRA = _done()", None)
        for r, lim in ((100_000, 300), (400_000, 1024), (1_000_000, 2048))
    }, 1)
    # The PC queue (sprint, 2026-12-22): reductions down the stored columns of the big file
    # (max(A, axis=0) read a 51 GB file 2.4-4 times on Windows before planner step 3) and the
    # in-place add of the loaded file (it wrote a second 51 GB file), at --n 80000 on the PC.
    out["pc_queue"] = ({
        "max(A,axis=0)": (big, "s = pc.max(A, axis=0)", None),
        "argmax(A,axis=0)": (big, "s = pc.argmax(A, axis=0)", None),
        "sum(A,axis=0)": (big, "s = pc.sum(A, axis=0)", None),
        "max(A.T,axis=1)": (big, "s = pc.max(A.T, axis=1)", None),
        "A+=1[loaded]": (big, "A += 1.0; A[0, 0]", None),
    }, 1)
    # The disk's own speed (sprint, 2026-12-22: Linux against Windows): every other row's bytes per
    # second are read as a share of these. Plain Python, no engine: the big file read from its start
    # in 8 MiB pieces, through the page cache (as the engine's reads go; the harness empties the
    # cache first) and past it (O_DIRECT / FILE_FLAG_NO_BUFFERING: the device alone), and 8 GiB
    # written to a new file the same two ways (the buffered one timed to the end of its fsync).
    # EXTRA is the speed in MB/s (2^20 bytes).
    raw = RAW_IO + f"NAME = '{_big_names(big_n)[0]}'\n"
    out["disk_raw"] = ({
        "raw:read(cache)": (raw, "EXTRA = _raw_read(NAME, False)", None),
        "raw:read(direct)": (raw, "EXTRA = _raw_read(NAME, True)", None),
        "raw:write(cache+fsync)": (raw, "EXTRA = _raw_write('tmp_out.npy', 8 << 30, False)", None),
        "raw:write(direct)": (raw, "EXTRA = _raw_write('tmp_out.npy', 8 << 30, True)", None),
    }, 1)
    out["dense_mirror"] = ({
        "C64+C64.T": (c64, "B = A + A.T; B[0, 0]", None),
        "C64+C64.H": (c64, "B = A + A.H; B[0, 0]", None),
        "C64-C64.H": (c64, "B = A - A.H; B[0, 0]", None),
        "save(C64+C64.H)": (c64, "pc.save(A + A.H, 'tmp_out.pycauset')", None),
    }, 1)
    # Lane A (catalog 600): save_npy of the packed float32 triangle (4.2 GB, n = 46,000) at
    # --balloon 11.5; ",panels" is the old route (each panel of rows a new storage, then exported),
    # the engine's write into the payload turned off.
    panels = "pc._native._write_dense_section = lambda *a: False\n"
    out["npy_write"] = ({
        "save_npy(T)": (tr, "pc.save_npy(T, 'tmp_out.npy')", None),
        "save_npy(T),panels": (tr + panels, "pc.save_npy(T, 'tmp_out.npy')", None),
        "save_npy(T.T)": (tr, "pc.save_npy(T.T, 'tmp_out.npy')", None),
        "save_npy(T*2)": (tr, "pc.save_npy(T * 2, 'tmp_out.npy')", None),
        "T+1": (tr, "C = T + 1; C[0, 0]", None),
    }, 1)
    # Lane A (catalog 599): element-wise bool results of the packed bool symmetric file (4.2 GB,
    # n = 92,000) at --balloon 11.5.
    out["bool_symmetric"] = ({
        "~B": (bb, "C = ~B; C[0, 0]", None),
        "B^True": (bb, "C = B ^ True; C[0, 0]", None),
        "B&B": (bb, "C = B & B; C[0, 0]", None),
        "sum(B&B)": (bb, "d = pc.sum(B & B)", None),
        "sum(B)": (bb, "d = pc.sum(B)", None),
        "B*2": (bb, "C = B * 2; C[0, 0]", None),
    }, 1)
    # The plan at the shared entry points (E4 sites 6, 28, 31, 34-35; PRs 532-546): each family's
    # entry past the RAM, the big file's (run with --n and --balloon so that it is past what is
    # free): zip, map, reduce, scan, the gathers (a fancy index, a flip), a transposed read in
    # bands, and save.
    out["entry_plans"] = ({
        "zip:A+1": (big, "C = A + 1.0; C[0, 0]", None),
        "zip:A+A.T": (big, "C = A + A.T; C[0, 0]", None),
        "map:abs(A)": (big, "C = pc.abs(A); C[0, 0]", None),
        "reduce:sum(A)": (big, "s = pc.sum(A)", None),
        "reduce:sum(A.T,axis=0)": (big, "s = pc.sum(A.T, axis=0)", None),
        "scan:cumsum(A,axis=1)": (big, "C = pc.cumsum(A, axis=1); C[0, 0]", None),
        "gather:A[idx]": (big + "idx = np.arange(0, N, 3)\n", "C = A[idx]; C[0, 0]", None),
        "gather:flip(A,0)": (big, "C = pc.flip(A, 0); C[0, 0]", None),
        "bands:A.T.copy()": (big, "C = A.T.copy(); C[0, 0]", None),
        "save:save(A)": (big, "pc.save(A, 'tmp_out.pycauset')", None),
    }, 1)
    # Planner D2 leftovers (#216 A42, A46) on the packed int8 and bool symmetric files (4.2 GB,
    # n = 92,000) at --balloon 11.5: the dense writes of a mirrored class (save_npy: each element
    # once, 8.5 GB), strided slices, and the mirrored bool results.
    out["planner_d2"] = ({
        "save_npy(I8)": (i8b, "pc.save_npy(S, 'tmp_out.npy')", None),
        "I8[::3]": (i8b, "C = S[::3]; C[0, 0]", None),
        "I8[:,::3]": (i8b, "C = S[:, ::3]; C[0, 0]", None),
        "~B": (bb, "C = ~B; C[0, 0]", None),
        "B&B": (bb, "C = B & B; C[0, 0]", None),
    }, 1)
    # Catalog 538: one element written beside a live view copies the whole storage first (1.15 GB).
    a12 = "N = 12000\nA = pc.matrix(rng.random((N, N)))\n"
    loaded = a12 + "pc.save(A, 'wbv.pycauset'); del A\nA = pc.load('wbv.pycauset'); A[0, 0]\n"
    out["write_beside_view"] = ({
        "beside A[:2,:2]": (a12 + "W = A[:2, :2]\n", "A[0, 0] = 1.0", None),
        "beside A.T": (a12 + "W = A.T\n", "A[0, 0] = 1.0", None),
        "beside 2*A": (a12 + "W = 2 * A\n", "A[0, 0] = 1.0", None),
        "beside A[:2,:2],loaded": (loaded + "W = A[:2, :2]\n", "A[0, 0] = 1.0", None),
        "loop,n=4000": ("A = pc.matrix(rng.random((4000, 4000)))\n",
                        "for i in range(100):\n    w = A[i:i + 1, :1]; A[i, 0] = float(i)", None),
    }, 1)
    # The bool symmetric family read by mirror tiles (planner D2; a byte an element, it had no block
    # reader): b92k_sym = s92k_i8.astype(bool) (4.2 GB packed, n = 92,000; s92k_i8 = A + A.T of the
    # int8 a92k_i8 file) at --balloon 11.5.
    bs = "B = pc.load('b92k_sym.pycauset'); B[0, 0]\n"
    out["bool_symmetric_tiles"] = ({
        "where(B,B,B)": (bs, "C = pc.where(B, B, B); C[0, 0]", None),
    }, 1)
    # where / clip of transposed views (planner D2): the condition A.T > 0 is a transposed bool matrix,
    # with which the three-operand loop read A.T by logical rows (its storage's columns); now run on
    # the transposes. The int8 n = 92,000 dense file (8.5 GB; a92k_i8 = the random .npy saved) at
    # --balloon 11.5.
    a8 = "A = pc.load('a92k_i8.pycauset'); A[0, 0]\n"
    out["transposed_select"] = ({
        "where(A.T>0,A.T,0)": (a8, "C = pc.where(A.T > 0, A.T, 0); C[0, 0]", None),
        "where(A.T,A.T,1)": (a8, "C = pc.where(A.T, A.T, 1); C[0, 0]", None),
    }, 1)
    # Catalog 771 (a freeze): T + T.T of a packed triangle into its symmetric result read T.T's
    # rows down the stored columns (a triangle's transpose had no known zeros, and its one-element
    # reads read the whole stored column). t32k_c64 = triu of the c32k_c64 file (4.1 GB packed
    # complex64) at --balloon 11.5.
    t64 = "T = pc.load('t32k_c64.pycauset'); T[0, 0]\n"
    out["triangle_transpose"] = ({
        "T+T.T": (t64, "S = pc.materialize(T + T.T); S[0, 0]", None),
        "T*T.T": (t64, "S = pc.materialize(T * T.T); S[0, 0]", None),
    }, 1)
    # The magnitude scan of a Hermitian kind (planner D2): a scaled view's next factor folds only
    # where the stored magnitudes allow, and the scan read the packed storage in full (its lower half
    # by stored columns) instead of its upper half. h32k_c64 = A + A.conj().T of the c32k_c64 file
    # (4.1 GB packed complex64) at --balloon 11.5.
    h64 = "H = pc.load('h32k_c64.pycauset'); H[0, 0]\n"
    out["hermitian_magnitudes"] = ({
        "(H*0.5)*2": (h64, "X = (H * 0.5) * 2; X[0, 0]", None),
        "((H*0.5)*64).astype(int8)": (h64, "Y = ((H * 0.5) * 64).astype(pc.int8); Y[0, 0]", None),
    }, 1)
    # Catalog 492: parts of a pending float product (n = 8,000, 512 MB a matrix): the diagonal, an
    # element and row windows, in RAM and under a 1 GB limit (the product past the memory).
    parts = {}
    for where, lim in (("ram", None), ("1GB", GiB)):
        parts[f"diagonal(A@B)[{where}]"] = (m8, "d = pc.diagonal(A @ B)", lim)
        parts[f"(A@B)[i,j][{where}]"] = (m8, "x = (A @ B)[4000, 17]", lim)
        parts[f"(A@B)[:4][{where}]"] = (m8, "W = (A @ B)[:4]; W[0, 0]", lim)
        parts[f"(A@B)[:4,:4][{where}]"] = (m8, "W = (A @ B)[:4, :4]; W[0, 0]", lim)
    out["product_parts"] = (parts, 1)
    # Read gate cells past the memory (planner D2): a transposed triangle into a triangle (tril,
    # triu of T.T) and argmax / argmin of a transposed view, of an int8 n = 92,000 dense file
    # (8.5 GB; a92k_i8 = the random .npy saved) and its triu (t92k_i8, 4.2 GB) at --balloon 11.5.
    a8 = "A = pc.load('a92k_i8.pycauset'); A[0, 0]\n"
    t8 = "T = pc.load('t92k_i8.pycauset'); T[0, 0]\n"
    out["transposed_reads"] = ({
        "tril(T)": (t8, "C = pc.tril(T); C[0, 0]", None),
        "triu(T.T)": (t8, "C = pc.triu(T.T); C[0, 0]", None),
        "argmax(T.T)": (t8, "d = pc.argmax(T.T)", None),
        "argmax(A.T)": (a8, "d = pc.argmax(A.T)", None),
        "argmin(A.T*2)": (a8, "d = pc.argmin(A.T * 2)", None),
    }, 1)
    # Complex extremes of a transpose (the first nan by position, read in stored order): a random
    # complex64 file of 8.2 GB (n = 32,000; c32k_c64 = the random .npy saved) at --balloon 11.5.
    c64 = "A = pc.load('c32k_c64.pycauset'); A[0, 0]\n"
    out["transposed_reads"][0].update({
        "max(Ac.T)": (c64, "d = pc.max(A.T)", None),
        "ptp(Ac.T)": (c64, "d = pc.ptp(A.T)", None),
    })
    return out


def _account_text(a: dict | None) -> str:
    """The memory account's check on the result line: what the worst plan took past its claims."""
    if not a or not a.get("samples"):
        return ""
    return f"  account +{a['unaccounted'] / 2**20:.0f} MB past {a['claimed'] / 2**20:.0f} claimed ({a['op']})"


def _big_names(n: int) -> tuple[str, str]:
    """The past-RAM files for a given n: the random matrix and its symmetric A + A.T."""
    return f"a{n // 1000}k.pycauset", f"s{n // 1000}k.pycauset"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="only these measurements of the chosen cases (by name)")
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="seconds before a measurement is stopped and recorded as timed out (default 600)")
    ap.add_argument("--dir", default=None, help="working directory for the files (default: a temporary one)")
    ap.add_argument("--python", default=None,
                    help="the pycauset package directory to measure (default: this tree's python/), e.g. an older "
                         "commit's worktree, to compare two builds on the same files in one session")
    ap.add_argument("--balloon", type=float, default=0.0,
                    help="GiB of anonymous memory another process holds for the whole run (no swap: it cannot be "
                         "paged out), so 'past RAM' is real machine-wide pressure, not a cgroup")
    ap.add_argument("--guard-each", type=int, default=0, metavar="FLOOR_MB",
                    help="run each measurement in a guard of its own (benchmarks/guard.py) with this memory floor; "
                         "a measurement it stops is recorded as stopped and the run goes on")
    ap.add_argument("--guard-commit-cap", type=int, default=0, metavar="MB",
                    help="Windows, with --guard-each: each measurement's committed memory cap (a copy-on-write map "
                         "of a file is charged in full: under the cap it is refused instead of growing the page file)")
    ap.add_argument("--n", type=int, default=46000,
                    help="order of the past-RAM matrix (default 46,000: 17 GB float64; pick 1.5x the RAM)")
    benchdb.add_arguments(ap)
    a = ap.parse_args(argv)
    global GUARD_FLOOR_MB, GUARD_CAP_MB
    GUARD_FLOOR_MB, GUARD_CAP_MB = a.guard_each, a.guard_commit_cap
    if a.python:
        global PYTHON_DIR
        PYTHON_DIR = Path(a.python).resolve()
    if not sys.platform.startswith("linux") and not WINDOWS:
        raise SystemExit("Linux and Windows only (/proc counters, or psutil on Windows)")
    if WINDOWS and a.balloon:
        raise SystemExit("--balloon is Linux only: Windows pages the balloon out, so it is no real pressure")
    work = Path(a.dir or tempfile.mkdtemp(prefix="pycauset-residency-"))
    work.mkdir(parents=True, exist_ok=True)
    allc = cases(work, a.n)
    an, sn = _big_names(a.n)
    optional = ("file_bands", "pc_queue", "disk_raw", "inram_trace", "planner_d2",
                "matmul_ooc", "eig_below_ram", "hunt4_fixes", "past_ram_pair", "past_ram_pair_46k", "past_ram_inplace",
                "hunt4", "strided", "gram_thin", "mixed_matvec", "int_file", "hunt5_packed", "hunt5_c64", "hunt5_f32",
                "hunt6", "hunt7", "hunt7b", "hunt7_compare", "hunt8", "hunt9", "hunt9b", "hunt10", "hunt11", "hunt12",
                "hunt13", "hunt13b",
                "scorecard", "scorecard_pc", "eig_width", "save_product", "grid_product", "past_ram_writes",
                "selections", "unsigned_file", "packed_windows", "packed_converted", "packed_int", "packed_thin",
                "packed_lazy", "packed_cast", "dense_scaled", "dense_mirror", "dense_half",
                "npy_write", "bool_symmetric", "export_view", "planner", "entry_plans", "product_parts",
                "write_beside_view", "transposed_select", "transposed_copy", "bool_symmetric_tiles",
                "hermitian_magnitudes", "triangle_transpose", "transposed_reads", "win_sparse", "win_disk_fixes",
                "producers", "limit_transpose")
    chosen = a.cases or [c for c in allc if c not in optional]
    if any(c in chosen for c in ("writebehind", "matmul_ooc", "load_npy")):
        make_npy(work / "a16k.npy", 16000, 0)
        make_npy(work / "b16k.npy", 16000, 1)
    if any(c in chosen for c in ("reduce", "linalg", "io")):
        make_npy(work / "a16k.npy", 16000, 0)
        make_npy(work / "a8k.npy", 8000, 2)
        if not (work / "a8k.npz").exists():
            import numpy as np
            np.savez(work / "a8k.npz", array=np.load(work / "a8k.npy"))
        if not (work / "s16k.pycauset").exists():
            sym = ("import pycauset as pc; A = pc.load_npy('a16k.npy')\n"
                   "pc.save(pc.matrix(A + A.T), 's16k.pycauset')")
            subprocess.run([sys.executable, "-c", sym],
                           cwd=work, env=dict(os.environ, PYTHONPATH=str(PYTHON_DIR)), check=True)
    # The past-RAM files are made only when a chosen measurement opens them (each is GBs of disk).
    setups = "".join(st for c in chosen for name, (st, _, _) in allc[c][0].items() if not a.only or name in a.only)
    if any(f in setups for f in (an, sn)) and not (work / an).exists():
        make_pycauset(work, an.split(".")[0], a.n, 5)  # random values (round 3's first run used a constant 1.5)
    if sn in setups and not (work / sn).exists():
        sym = f"import pycauset as pc; A = pc.load('{an}'); pc.save(A + A.T, '{sn}')"
        subprocess.run([sys.executable, "-c", sym],
                       cwd=work, env=dict(os.environ, PYTHONPATH=str(PYTHON_DIR)), check=True)
    if "a30k.pycauset" in setups and not (work / "a30k.pycauset").exists():
        make_pycauset(work, "a30k", 30000, 6)
    if "a80k_i8.pycauset" in setups and not (work / "a80k_i8.pycauset").exists():
        make_pycauset(work, "a80k_i8", 80000, 8, int8=True)
    for case, tag, n in (("past_ram_pair", "34k", 34000), ("past_ram_pair_46k", "46k", 46000)):
        if case not in chosen:
            continue
        for name, value in ((f"a{tag}", 1.5), (f"b{tag}", 0.5)):
            if not (work / f"{name}.pycauset").exists():
                make = ("import pycauset as pc; pc._native._set_thread_placement(1)\n"
                        f"pc.save(pc.full(({n}, {n}), {value}), '{name}.pycauset')")
                subprocess.run([sys.executable, "-c", make],
                               cwd=work, env=dict(os.environ, PYTHONPATH=str(PYTHON_DIR)), check=True)
    if "retest" in chosen or "hunt" in chosen:
        for name, seed in (("a12k", 3), ("b12k", 4)):
            if not (work / f"{name}.pycauset").exists():
                make_npy(work / f"{name}.npy", 12000, seed)
                save = f"import pycauset as pc; pc.save(pc.load_npy('{name}.npy'), '{name}.pycauset')"
                subprocess.run([sys.executable, "-c", save],
                               cwd=work, env=dict(os.environ, PYTHONPATH=str(PYTHON_DIR)), check=True)
    if any(c in chosen for c in ("load_npy", "reduce", "io")) and not (work / "a16k.pycauset").exists():
        save = "import pycauset as pc; pc.save(pc.load_npy('a16k.npy'), 'a16k.pycauset')"
        subprocess.run([sys.executable, "-c", save],
                       cwd=work, env=dict(os.environ, PYTHONPATH=str(PYTHON_DIR)), check=True)
    settings = {}
    if a.python:  # the build measured is not this tree's: name its commit in the run's profile
        rev = subprocess.run(["git", "-C", str(PYTHON_DIR), "rev-parse", "HEAD"], capture_output=True, text=True)
        settings = {"measured_python": str(PYTHON_DIR), "measured_commit": rev.stdout.strip() or "unknown"}
    if WINDOWS:
        import psutil
        vm = psutil.virtual_memory()
        settings.update(platform="windows", ram_bytes=vm.total, available_bytes_at_start=vm.available,
                        cache_drop="none (Windows has no drop_caches): before each measurement the script reads "
                                   "the largest other file of the working directory (up to the RAM's size) to push "
                                   "the measured file's pages out of the standby list",
                        read_bytes_note="read_bytes / written_bytes leave out paging I/O (mapped-file reads) on "
                                        "Windows; device_read_bytes (machine-wide, idle machine) are the passes",
                        peak_note="peak_bytes is the process's peak working set (peak_wset), not reset at the start")
    if any(c in chosen for c in BIG_CASES):
        settings.update(past_ram_n=a.n, past_ram_file_bytes=(work / an).stat().st_size)
    balloon = start_balloon(a.balloon) if a.balloon else None
    if balloon:
        import psutil
        settings.update(balloon_bytes=int(a.balloon * GiB),
                        available_with_balloon_bytes=psutil.virtual_memory().available)
        print(f"balloon: {a.balloon} GiB held, {settings['available_with_balloon_bytes'] / GiB:.1f} GiB available",
              flush=True)
    if a.guard_each:
        settings["guard_each_floor_mb"] = a.guard_each
        if a.guard_commit_cap:
            settings["guard_commit_cap_mb"] = a.guard_commit_cap
    run = benchdb.Run("residency", a, settings=settings)
    if WINDOWS:
        run.profile["evicted_with"] = EVICTED  # (filled as the measurements go: read in place of drop_caches)
    for case in chosen:
        table, repeat = allc[case]
        for name, (setup, code, limit) in table.items():
            if a.only and name not in a.only:
                continue
            # Shown as an interactive session (tools/pc_watch.py tails it): the setup, then the timed statement.
            print(f'# {case}  {name}', flush=True)
            for line in (setup + code).splitlines():
                print(('>>> ' if line[:1] not in (' ', '\t') else '... ') + line, flush=True)
            try:
                rs = []
                for _ in range(repeat):
                    _balloon_alive(balloon)
                    rs.append(measure(setup, code, work, limit, a.timeout))
                    _balloon_alive(balloon)
                    for f in ("tmp_out.pycauset", "tmp_out.npy"):  # (a saved result: the disk is the limit)
                        (work / f).unlink(missing_ok=True)
            except GuardStop as e:  # stopped by its guard: recorded with 0 s and the guard's reason
                run.add(name, [0.0], group=case, error=str(e), guard_stopped=True)
                print(f"{case:12} {name:44} STOPPED BY THE GUARD: {e}", flush=True)
                run.save()
                continue
            except RuntimeError as e:  # a refusal is a result too (recorded with 0 s and its error)
                msg = str(e).strip().splitlines()[-1]
                run.add(name, [0.0], group=case, error=msg, **({"memory_limit_bytes": limit} if limit else {}))
                print(f"{case:12} {name:44} REFUSED: {msg[:200]}", flush=True)
                run.save()
                continue
            last = rs[-1]
            extra = {k: last[k] for k in ("peak_growth_bytes", "peak_bytes", "written_bytes", "read_bytes",
                                          "device_written_bytes", "device_read_bytes", "temp_files_peak",
                                          "write_behind_passes", "pressure")}
            if last.get("extra"):
                extra["observed"] = last["extra"]
            if last.get("io_routes"):
                extra["io_routes"] = last["io_routes"]  # the call's read / write routes, with their counts
            if last.get("ledger"):
                # The engine's own traffic (the I/O ledger): explicit reads and writes, and the bytes
                # it moved through mappings; the device's figures above less these are the system's own.
                extra["ledger"] = last["ledger"]
            if last.get("account") and last["account"].get("samples"):
                # The memory account's check (MEMORY_PLAN.md §10.2): the worst governing plan's
                # claim against the private memory it took (Windows commit and private working set).
                # (Not `a`: that is the arguments, read again by the next case: a.only.)
                acct = last["account"]
                extra["account"] = {k: acct[k] for k in ("op", "claimed", "grown", "unaccounted",
                                                      "unaccounted_resident", "tolerance", "within")}
            if limit:
                extra["memory_limit_bytes"] = limit
            if last.get("timed_out"):
                extra["timed_out"] = True
            if last.get("guard"):
                extra["guard"] = last["guard"]  # pauses it came back from
            run.add(name, [r["seconds"] for r in rs], group=case, **extra)
            run.save()  # after each measurement: a long group stopped midway keeps what it measured
            best = min(r["seconds"] for r in rs)
            print(f"{case:12} {name:44} {best:8.3f} s  peak +{last['peak_growth_bytes'] / 2**20:7.0f} MB"
                  f"  wrote {last['written_bytes'] / 2**20:7.0f} MB  read {last['read_bytes'] / 2**20:8.0f} MB"
                  f"  device read {last['device_read_bytes'] / 2**20:8.0f} MB  passes {last['write_behind_passes']}"
                  + _account_text(last.get("account"))
                  + ("  TIMED OUT" if last.get("timed_out") else ""),
                  flush=True)
            if last.get("io_routes"):
                print("    routes: " + ", ".join(f"{k} x{v}" for k, v in sorted(last["io_routes"].items())), flush=True)
            for g in last.get("guard") or []:
                print("    " + g, flush=True)
            run.save()  # after each measurement (the same file): a run stopped later keeps what it measured
    if balloon:
        balloon.kill()
    path = run.save()
    if path:
        print("recorded", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
