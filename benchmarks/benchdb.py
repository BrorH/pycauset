"""The benchmark database: every benchmark run, kept (BENCHMARKS.md, "The database").

A run is one JSON file in pytest-benchmark's format (its `machine_info`, `commit_info`,
`datetime`, `version` and `benchmarks` list, each benchmark with `name`, `fullname`, `group`,
`params`, `stats` and `extra_info`), so `py.test-benchmark --storage benchmarks/db list|compare`
reads the database as well as this module does. What the format leaves open is fixed here:

* the file is `benchmarks/db/<machine>/<UTC time>_<commit>[-dirty]_<suite>.json`; `<machine>`
  names the hardware and OS (`Linux-x86_64-intel-xeon-platinum-8370c-4c`), never the host name;
* `profile` (top level) is how the run was made: a name (`--profile`, default `default`;
  the batch benchmark uses `ci-batch`) and the settings that move timings (engine and BLAS
  threads, timer, build, the environment variables that change the engine);
* `software` (top level): Python, NumPy, SciPy, PyCauset and its BLAS;
* `extra_info.unit` is the unit of `stats` (`s` unless said: the speed gate records
  `instructions`, backfilled tables may record `ratio`), `extra_info.better` `lower` or `higher`;
* `suite` (top level) is the script, `argv` its arguments; `backfill` (top level), when
  present, says where a run recorded before this database was reconstructed from.

Every script in benchmarks/ (and `tests.atlas.timing`, `tools/speed_gate.py`) records its run
unless given `--no-record`; `--db DIR` or `PYCAUSET_BENCH_DB` puts it elsewhere. Commit the
files: the database is the repository's `benchmarks/db/`, appended to and never rewritten. A run
of more than 2,000 benchmarks (the atlas timing) is saved compact as `.json.gz`, which
pytest-benchmark's own commands do not open (this module's do).

    python benchmarks/benchdb.py list [--suite S] [--machine M]
    python benchmarks/benchdb.py show RUN                   # one run's table
    python benchmarks/benchdb.py compare OLD NEW            # two runs, benchmark by benchmark
    python benchmarks/benchdb.py history NAME [--suite S]   # one benchmark across every run
    python benchmarks/benchdb.py latest SUITE [--profile P] # the newest run's commit and file

RUN is a file, or a unique part of a file name under the database (`20261218`, `a2eddf7c`).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "benchmarks" / "db"
FORMAT_VERSION = "5.1.0"  # the pytest-benchmark file format these files follow
BIG = 2000  # a run with more benchmarks than this is saved as .json.gz
# The environment a run records: the BLAS's thread settings and every PYCAUSET_* variable set (the
# engine's own: PYCAUSET_MEMORY_LIMIT, PYCAUSET_BACKING_DIR, PYCAUSET_PROGRESS, PYCAUSET_IO_TRACE;
# and the benchmark's), so a switch added later is recorded without an edit here.
ENGINE_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_THREAD_TIMEOUT")


def recorded_env() -> dict[str, str]:
    return {k: v for k, v in sorted(os.environ.items()) if k in ENGINE_ENV or k.startswith("PYCAUSET_")}


# --- the machine, the software, the commit --------------------------------------------------

def _cpu_brand() -> str:
    system = platform.system()
    try:
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        elif system == "Windows":
            import winreg

            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        elif system == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
    except Exception:  # noqa: BLE001 (a machine description, not a result: unknown is an answer)
        pass
    return platform.processor() or "unknown-cpu"


def _cpu_flags() -> list[str]:
    """The vector extensions the kernels pick between (Linux reports them; elsewhere empty)."""
    want = ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vpopcntdq", "bmi2")
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                have = set(line.split(":", 1)[1].split())
                return [f for f in want if f in have]
    except OSError:
        pass
    return []


def _ram_bytes() -> int | None:
    try:
        if platform.system() == "Windows":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "tpage", "apage", "tvirt", "avirt", "aext")]

            s = MemoryStatus()
            s.length = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return int(s.total)
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        return None


def machine_info() -> dict:
    brand = _cpu_brand()
    return {
        "node": "",  # pytest-benchmark records the host name; this database does not
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "python_compiler": platform.python_compiler(),
        "cpu": {"brand_raw": brand, "count": os.cpu_count(), "flags": _cpu_flags()},
        "ram_bytes": _ram_bytes(),
        "ci": os.environ.get("GITHUB_ACTIONS") == "true" and {
            "runner": os.environ.get("RUNNER_NAME", ""), "image": os.environ.get("ImageOS", ""),
            "run": os.environ.get("GITHUB_RUN_ID", "")} or None,
    }


def machine_id(info: dict) -> str:
    brand = re.sub(r"\((r|tm)\)|cpu|processor|\d+-core|@", " ", info["cpu"]["brand_raw"].lower())
    brand = re.sub(r"[^a-z0-9.]+", "-", brand).strip("-")
    return f"{info['system']}-{info['machine']}-{brand}-{info['cpu']['count']}c"


def _git(*args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def commit_info() -> dict:
    sha = _git("rev-parse", "HEAD")
    if not sha:
        return {"id": "unversioned", "time": None, "author_time": None, "dirty": False,
                "project": "pycauset", "branch": "(unknown)"}
    return {
        "id": sha,
        "time": _git("show", "-s", "--format=%cI", sha),
        "author_time": _git("show", "-s", "--format=%aI", sha),
        # Changes to tracked files only, outside the database (a run just recorded is not one).
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)benchmarks/db")),
        "project": "pycauset",
        "branch": os.environ.get("GITHUB_REF_NAME") or _git("rev-parse", "--abbrev-ref", "HEAD") or "(unknown)",
        "subject": _git("show", "-s", "--format=%s", sha),
    }


def software_info() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "pycauset"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = getattr(m, "__version__", "?")
    pc = sys.modules.get("pycauset")
    if pc is not None:
        try:
            out["pycauset_file"] = os.path.relpath(pc.__file__, ROOT) if str(pc.__file__).startswith(str(ROOT)) \
                else "installed"
            info = pc._native._blas_info()
            out["blas"] = {"config": info.get("config"), "threads": info.get("threads")}
            # The record every saved .pycauset file carries (pc.info's `writer`): one definition.
            from pycauset._internal.provenance import writer

            out["writer"] = writer()
            out["engine_threads"] = pc.get_num_threads()
        except Exception as e:  # noqa: BLE001
            out["blas"] = {"error": repr(e)}
    return out


# --- statistics --------------------------------------------------------------------------

def stats(samples: list[float]) -> dict:
    """pytest-benchmark's `stats` of a list of samples (one call each)."""
    xs = sorted(float(x) for x in samples)
    n = len(xs)
    mean = statistics.fmean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    if n > 1:
        q1, _, q3 = statistics.quantiles(xs, n=4, method="inclusive")
    else:
        q1 = q3 = xs[0]
    iqr = q3 - q1
    lo = min(x for x in xs if x >= q1 - 1.5 * iqr)
    hi = max(x for x in xs if x <= q3 + 1.5 * iqr)
    iqr_out = sum(x < q1 - 1.5 * iqr or x > q3 + 1.5 * iqr for x in xs)
    sd_out = sum(abs(x - mean) > sd for x in xs) if sd else 0
    return {
        "min": xs[0], "max": xs[-1], "mean": mean, "stddev": sd, "rounds": n,
        "median": statistics.median(xs), "iqr": iqr, "q1": q1, "q3": q3,
        "iqr_outliers": iqr_out, "stddev_outliers": sd_out, "outliers": f"{sd_out};{iqr_out}",
        "ld15iqr": lo, "hd15iqr": hi, "ops": (1.0 / mean) if mean > 0 else 0.0,
        "total": math.fsum(xs), "iterations": 1, **({"data": [float(x) for x in samples]} if n > 1 else {}),
    }


# --- a run ---------------------------------------------------------------------------------

def guard() -> None:
    """Every recorded run is guarded against freezing the machine (guard.py: a watcher process,
    on Windows a commit cap). PYCAUSET_GUARD=off turns it off (a run guarded from outside)."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_pycauset_bench_guard", Path(__file__).with_name("guard.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except ImportError as e:  # psutil missing: no silent unguarded run
        if os.environ.get("PYCAUSET_GUARD") == "off":
            return
        raise SystemExit(f"[guard] cannot guard this run ({e}): pip install psutil, or set PYCAUSET_GUARD=off "
                         "for a run guarded from outside") from e
    mod.install()


def add_arguments(ap: argparse.ArgumentParser) -> None:
    guard()
    g = ap.add_argument_group("benchmark database (benchmarks/benchdb.py)")
    g.add_argument("--no-record", action="store_true", help="do not save this run in the database")
    g.add_argument("--db", default=None, help="database directory (default: $PYCAUSET_BENCH_DB or benchmarks/db)")
    g.add_argument("--profile", default=os.environ.get("PYCAUSET_BENCH_PROFILE", "default"),
                   help="name of the conditions this run was made under (ci-batch, quiet-desktop, ...)")


class Run:
    """One run of one suite: `time` or `add` its benchmarks, then `save` (once, at the end)."""

    def __init__(self, suite: str, args: argparse.Namespace | None = None, *, record: bool | None = None,
                 db: str | None = None, profile: str | None = None, settings: dict | None = None):
        guard()
        self.suite = suite
        self.record = (not getattr(args, "no_record", False)) if record is None else record
        self.db = Path(db or getattr(args, "db", None) or os.environ.get("PYCAUSET_BENCH_DB") or DB)
        self.profile = {"name": profile or getattr(args, "profile", None) or "default",
                        "timer": "time.perf_counter", **(settings or {})}
        self.argv = sys.argv[1:]
        self.started = _dt.datetime.now(_dt.timezone.utc)
        self.commit = commit_info()  # the tree measured is the one at the start (a run may save midway)
        self.benchmarks: list[dict] = []

    def add(self, name: str, samples: list[float] | float, *, group: str | None = None,
            params: dict | None = None, unit: str = "s", better: str = "lower", **extra) -> None:
        if not isinstance(samples, (list, tuple)):
            samples = [samples]
        samples = [s for s in samples if s is not None and not (isinstance(s, float) and math.isnan(s))]
        if not samples:
            return
        params = params or {}
        label = name + (f"[{','.join(f'{k}={v}' for k, v in params.items())}]" if params else "")
        self.benchmarks.append({
            "group": group, "name": label, "fullname": f"{self.suite}::{group or ''}::{label}",
            "params": params or None, "param": ",".join(str(v) for v in params.values()) or None,
            "extra_info": {"unit": unit, "better": better, **extra},
            "options": {"timer": self.profile["timer"]} if unit == "s" else {},
            "stats": stats(samples),
        })

    def time(self, fn, repeat: int, name: str, **kw) -> list[float]:
        """Call `fn` `repeat` times, record the wall-clock samples, return them."""
        out = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            out.append(time.perf_counter() - t0)
        self.add(name, out, **kw)
        return out

    def document(self) -> dict:
        env = recorded_env()
        return {
            "machine_info": machine_info(), "commit_info": self.commit,
            "benchmarks": self.benchmarks, "datetime": self.started.isoformat(), "version": FORMAT_VERSION,
            "suite": self.suite, "argv": self.argv, "profile": {**self.profile, "env": env},
            "software": software_info(),
            "duration_s": round((_dt.datetime.now(_dt.timezone.utc) - self.started).total_seconds(), 3),
        }

    def save(self) -> Path | None:
        if not self.record or not self.benchmarks:
            return None
        doc = self.document()
        # A run saved again as it goes (after each measurement) rewrites its own file.
        self.path = write(doc, self.db, getattr(self, "path", None))
        return self.path


def write(doc: dict, db: Path | str = DB, path: Path | None = None) -> Path:
    c = doc["commit_info"]
    when = _dt.datetime.fromisoformat(doc["datetime"]).astimezone(_dt.timezone.utc)
    while path is None:  # two runs started in the same second (a refusal, then the next): the next second
        dirty = "-dirty" if c.get("dirty") else ""
        name = f"{when.strftime('%Y%m%dT%H%M%SZ')}_{c['id'][:8]}{dirty}_{doc['suite']}.json"
        path = Path(db) / machine_id(doc["machine_info"]) / name
        if path.exists() or path.with_suffix(".json.gz").exists():
            path = None
            when += _dt.timedelta(seconds=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(doc["benchmarks"]) > BIG:  # the atlas (~30,000 entries): compact and compressed
        path = path.with_suffix(".json.gz") if path.suffix == ".json" else path
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
    else:
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"[benchdb] recorded {len(doc['benchmarks'])} benchmarks: {path}", file=sys.stderr)
    return path


# --- checking (tools/check_pr_rules.py) ------------------------------------------------------

RUN_NAME = re.compile(r"^\d{8}T\d{6}Z_([0-9a-f]{8}|unversio)(-dirty)?_[a-z0-9_]+\.json(\.gz)?$")


def validate(path: Path) -> list[str]:
    """What is wrong with a run file (nothing: an empty list)."""
    path = Path(path)
    if not RUN_NAME.match(path.name):
        return [f"{path}: name is not <UTC time>_<commit>[-dirty]_<suite>.json"]
    try:
        d = load(path)
    except (OSError, ValueError) as e:
        return [f"{path}: unreadable ({e})"]
    bad = [f"{path}: no `{k}`" for k in ("machine_info", "commit_info", "datetime", "version", "suite",
                                          "profile", "benchmarks") if k not in d]
    if bad:
        return bad
    if not d["benchmarks"]:
        bad.append(f"{path}: no benchmarks")
    if not d["commit_info"].get("id"):
        bad.append(f"{path}: no commit id")
    if path.parent.name != machine_id(d["machine_info"]):
        bad.append(f"{path}: in {path.parent.name}/, its machine is {machine_id(d['machine_info'])}")
    if not path.name.endswith(f"_{d['suite']}.json" + (".gz" if path.suffix == ".gz" else "")):
        bad.append(f"{path}: name does not end with its suite, {d['suite']}")
    for b in d["benchmarks"]:
        if not {"name", "fullname", "stats", "extra_info"} <= b.keys() or "min" not in b["stats"] \
                or "unit" not in b["extra_info"]:
            bad.append(f"{path}: benchmark {b.get('fullname', '?')} lacks name / stats.min / extra_info.unit")
            break
    return bad


# --- reading -----------------------------------------------------------------------------

def runs(db: Path | str = DB) -> list[Path]:
    return sorted([*Path(db).glob("*/*.json"), *Path(db).glob("*/*.json.gz")], key=lambda p: p.name)


def find(spec: str, db: Path | str = DB) -> Path:
    p = Path(spec)
    if p.is_file():
        return p
    hits = [r for r in runs(db) if spec in r.name]
    if len(hits) != 1:
        raise SystemExit(f"{spec!r} matches {len(hits)} runs: " + ", ".join(h.name for h in hits[:8]))
    return hits[0]


def _fmt(v: float, unit: str) -> str:
    if unit == "s":
        for scale, u in ((1, "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns")):
            if abs(v) >= scale:
                return f"{v / scale:.4g} {u}"
        return f"{v / 1e-9:.3g} ns"
    return f"{v:,.4g}" + ("" if unit in ("", "ratio") else f" {unit}")


def load(p: Path) -> dict:
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(p.read_text(encoding="utf-8"))


def _key(b: dict) -> str:
    return b["fullname"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=os.environ.get("PYCAUSET_BENCH_DB") or str(DB))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("list")
    s.add_argument("--suite")
    s.add_argument("--machine")
    s = sub.add_parser("show")
    s.add_argument("run")
    s = sub.add_parser("compare")
    s.add_argument("old")
    s.add_argument("new")
    s.add_argument("--threshold", type=float, default=0.05, help="mark changes larger than this fraction")
    s = sub.add_parser("history")
    s.add_argument("name", help="a part of the benchmark's full name")
    s.add_argument("--suite")
    s.add_argument("--machine")
    s = sub.add_parser("latest")
    s.add_argument("suite")
    s.add_argument("--profile")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        print("| run | machine | profile | commit | benchmarks |\n|---|---|---|---|---|")
        for p in runs(a.db):
            if a.machine and a.machine not in p.parent.name:
                continue
            d = load(p)
            if a.suite and d.get("suite") != a.suite:
                continue
            c = d["commit_info"]
            print(f"| {p.name} | {p.parent.name} | {d.get('profile', {}).get('name', '')} | "
                  f"{c['id'][:8]}{' (dirty)' if c.get('dirty') else ''} | {len(d['benchmarks'])} |")
        return 0
    if a.cmd == "show":
        d = load(find(a.run, a.db))
        print(f"{d['suite']} at {d['commit_info']['id'][:8]}, {d['datetime']}, "
              f"{d['machine_info']['cpu']['brand_raw']}, profile {d.get('profile', {}).get('name')}\n")
        print("| benchmark | min | median | rounds |\n|---|---|---|---|")
        for b in d["benchmarks"]:
            u = b["extra_info"].get("unit", "s")
            print(f"| {b['fullname'].split('::', 1)[1]} | {_fmt(b['stats']['min'], u)} | "
                  f"{_fmt(b['stats']['median'], u)} | {b['stats']['rounds']} |")
        return 0
    if a.cmd == "compare":
        old, new = (load(find(x, a.db)) for x in (a.old, a.new))
        ob = {_key(b): b for b in old["benchmarks"]}
        print("| benchmark | old min | new min | new / old |\n|---|---|---|---|")
        for b in new["benchmarks"]:
            o = ob.get(_key(b))
            if o is None:
                continue
            u, better = b["extra_info"].get("unit", "s"), b["extra_info"].get("better", "lower")
            r = b["stats"]["min"] / o["stats"]["min"] if o["stats"]["min"] else float("inf")
            worse = r > 1 + a.threshold if better == "lower" else r < 1 - a.threshold
            better_ = r < 1 - a.threshold if better == "lower" else r > 1 + a.threshold
            mark = " **worse**" if worse else (" better" if better_ else "")
            print(f"| {b['fullname'].split('::', 1)[1]} | {_fmt(o['stats']['min'], u)} | {_fmt(b['stats']['min'], u)} "
                  f"| {r:.3f}{mark} |")
        return 0
    if a.cmd == "history":
        print("| run | machine | commit | benchmark | min |\n|---|---|---|---|---|")
        for p in runs(a.db):
            if a.machine and a.machine not in p.parent.name:
                continue
            d = load(p)
            if a.suite and d.get("suite") != a.suite:
                continue
            for b in d["benchmarks"]:
                if a.name in b["fullname"]:
                    u = b["extra_info"].get("unit", "s")
                    print(f"| {p.name[:16]} | {p.parent.name} | {d['commit_info']['id'][:8]} | "
                          f"{b['fullname'].split('::', 1)[1]} | {_fmt(b['stats']['min'], u)} |")
        return 0
    if a.cmd == "latest":
        for p in reversed(runs(a.db)):
            d = load(p)
            if d.get("suite") == a.suite and (not a.profile or d.get("profile", {}).get("name") == a.profile):
                print(d["commit_info"]["id"], p)
                return 0
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
