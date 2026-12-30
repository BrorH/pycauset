"""Builds the engine explorer's data (tools/explorer/index.html reads data.json beside it).

    python tools/explorer/build.py --out DIR [--prs prs.json] [--since 2026-12-24]

The explorer is the human view of the engine map (documentation/internals/Architecture.md and its
chapters): the same facts, drawn as a network, a health chart per shared layer, a grid of every
routine against every layer, the known gaps, and what R2 has delivered. Everything is read from the
repository as it is, so a rebuild on a newer r2 shows the newer engine:

- the parts and connections: tools/explorer/engine.json (from the surveys of the code), plus a part
  for every file the map's file index names that no part covers yet;
- the routines: the adoption tables of the map's chapters (documentation/internals/engine-map/);
- the gaps: section 9 of the map, each compared with the map at --since (closed, changed, new);
- the locks: tools/layers.json and the counts it names (tools/check_layers.py), per day since
  --since from git history, so the page shows the bypass counts going down;
- the deliveries: merged pull requests into r2 (--prs: a JSON list of {n, t, d, p}, made with
  `gh api search/issues`; see fetch_prs) grouped by the R2 scope issue they name and by theme.

Writes DIR/data.json and copies index.html there; nothing in the repository changes.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MAP = "documentation/internals/Architecture.md"
CHAPTERS = ROOT / "documentation" / "internals" / "engine-map"
sys.path.insert(0, str(ROOT / "tools"))

CELLS = ["dtype", "class", "reads", "plan", "sizes", "writes", "scratch", "progress", "lazy"]
SCOPE = {74: "A. The operator and dtype layers", 75: "B. NumPy's element-wise family", 76: "C. Views and lazy forms",
         77: "D. The order layer", 78: "E. Posets", 79: "F. Eigen and linear algebra", 80: "G. Long runs and platforms",
         81: "H. Usability, docs, physics", 82: "I. Process", 83: "GPU research", 216: "Memory and disk as one system"}
THEMES = [  # (theme, scope issues, title words), first match wins
    ("Measurements", (), r"\b(benchmark|bench|PC runs?|batch run|timing|measure)"),
    ("Memory and disk", (216,), r"(memory|disk|past (the )?RAM|out of core|residen|page|plan\b|reads?\b|"
                                 r"writes?\b|spill|file)"),
    ("Shared layers", (74,), r"(operator|dtype|famil|zip|reduce|scan|once-through|layer|lock|key|"
                              r"door|ratchet|bypass|shared)"),
    ("NumPy functions", (75, 76), r"(numpy|np\.|ufunc|cumsum|sort|where|clip|round|argmax|reshape|out=)"),
    ("Causal sets", (77, 78), r"(causal|order layer|sprinkl|links?\b|interval|poset|spacetime|chain)"),
    ("Linear algebra", (79,), r"(eig|solve|\blu\b|svd|matmul|product|krylov|linalg|invers|cholesky|qr\b|det\b|expm)"),
    ("Windows and long runs", (80,), r"(windows|msvc|visual studio|macos|ctrl-c|progress|interrupt|thread)"),
    ("Docs and process", (81, 82), r"(doc|map|guide|catalog|handoff|readme|protocol)"),
    ("CI and tests", (), r"(\bCI\b|test|check|workflow|gate|atlas|fuzz)"),
]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def at(commit: str, path: str) -> str | None:
    try:
        return git("show", f"{commit}:{path}")
    except subprocess.CalledProcessError:
        return None


def gaps_of(text: str) -> list[dict]:
    sec = text[text.index("## 9. Known gaps"):]
    out, cur = [], None
    for block in re.split(r"\n(?=### |- )", sec):
        if block.startswith("### "):
            cur = block[4:].split("\n")[0].strip()
        elif block.startswith("- ") and cur:
            b = " ".join(line.strip() for line in block[2:].split("\n"))
            m = re.match(r"\*\*(.+?)\*\*\s*(.*)", b)
            out.append({"l": cur, "h": (m.group(1) if m else b[:60]).strip(" ."), "b": m.group(2) if m else b})
    return out


def compare_gaps(old: list[dict], new: list[dict]) -> list[dict]:
    """Each gap of the map now, marked against the map at --since: s = same, changed, new; and the
    old ones that are gone (closed)."""
    left = list(old)
    for g in new:
        best, score = None, 0.0
        for o in left:
            s = max(difflib.SequenceMatcher(None, o["h"], g["h"]).ratio(),
                    difflib.SequenceMatcher(None, o["b"][:400], g["b"][:400]).ratio())
            if s > score:
                best, score = o, s
        if best is not None and score >= 0.55:
            left.remove(best)
            g["s"] = "same" if best["b"] == g["b"] else "changed"
        else:
            g["s"] = "new"
    return new + [dict(o, s="closed") for o in left]


# A cell that does not start with yes / part / no / n/a names what the routine uses: read it by the
# words of the shared pieces (first match wins), or by the words of a routine's own.
WORDS = [
    ("no", r"^(raw|own|none)|std::vector|\bvector\b|new\[|python lists|per element|class set|class fill|"
           r"mapping|^dense|k[A-Z]\w*Bytes|constant"),
    ("n/a", r"^(ndarray|numpy array)"),
    ("part", r"^float64|^int64|^bits"),
    ("yes", r"parallelfor|parallelblocks|blocking|poolscratch|pooled|reader|read_rows|read_diagonal|recipe|"
            r"sink|io::stored|storedrows|destination|pending|lazy_|gather|^engine|^as above|caller's|producer's|"
            r"^per product|^given|^a's dtype|numpy table|^as products"),
]


def cell(text: str) -> tuple[str, str]:
    t = re.sub(r"[*`]", "", text).strip()
    low = t.lower()
    for v in ("n/a", "yes", "part", "no"):
        if low.startswith(v):
            return v, t
    for v, words in WORDS:
        if re.search(words, low):
            return v, t
    return "?", t


def routines() -> list[dict]:
    out = []
    for page in sorted(CHAPTERS.glob("*.md")):
        text = page.read_text(encoding="utf-8")
        m = re.search(r"^## Adoption.*?(?=^## |\Z)", text, re.S | re.M)
        if not m:
            continue
        head, cols = None, []
        for line in m.group(0).splitlines():
            if not line.startswith("|"):
                head = None if not line.strip() else head
                continue
            parts = [p.strip() for p in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
            if head is None:
                head = [re.sub(r"[^a-z]", "", p.lower().split("/")[0]) for p in parts]
                cols = [next((c for c in CELLS if h.startswith(c[:4])), None) for h in head]
                continue
            if set(line) <= set("|-: "):
                continue
            name = re.sub(r"[*]", "", parts[0])
            entry = " ".join(re.findall(r"`([^`]+)`", parts[0]))
            if "entry" in head and len(parts) > head.index("entry"):
                entry = re.sub(r"`", "", parts[head.index("entry")])
            c, notes = {}, {}
            for col, p in zip(cols, parts):
                if col:
                    c[col], notes[col] = cell(p)
            out.append({"n": re.sub(r"\s*\(`.*$", "", name).strip() or name, "e": entry, "g": page.stem,
                        "c": c, "t": {k: v for k, v in notes.items() if c.get(k) not in ("yes", "n/a")}})
    return out


def file_index(text: str) -> dict[str, str]:
    sec = text[text.index("## 7. The file index"):text.index("## 8.")]
    out = {}
    for line in sec.splitlines():
        parts = [p.strip() for p in line.strip().split("|")[1:-1]]
        if len(parts) == 2 and not set(parts[1]) <= set("-: "):
            for name in re.findall(r"`([\w./ -]+\.(?:hpp|cpp|def|py|pyi|html))`", parts[0]):
                out[name.rsplit("/", 1)[-1]] = re.sub(r"\[\[[^|\]]*\|([^\]]*)\]\]", r"\1", parts[1])
    return out


FOLDER_GROUP = [("src/bindings", "bindings"), ("python/", "python"), ("core/", "plan"), ("compute/ooc", "ooc"),
                ("compute/", "kernels"), ("order/", "order"), ("causet/", "order"), ("matrix/", "objects"),
                ("vector/", "objects"), ("math/", "entry")]


def add_files(comps: list[dict], index: dict[str, str]) -> list[str]:
    covered = {f.rsplit("/", 1)[-1] for c in comps for f in c.get("files") or []}
    import check_engine_map as cem  # the map's own list of sources
    added = []
    for p in cem.sources():
        rel = cem.rel(p)
        if p.name in covered or p.name in cem.GENERIC:
            continue
        group = next((g for k, g in FOLDER_GROUP if k in rel), "entry")
        comps.append({"id": "file-" + re.sub(r"[^a-z0-9]+", "-", p.name.lower()), "name": p.name, "group": group,
                      "files": [rel], "plain": index.get(p.name, "A file the map names; no survey describes it yet."),
                      "owns": "", "entry_points": [], "doc": MAP, "areas": ["file index"], "new": True})
        added.append(rel)
    return added


def locks(since: str) -> tuple[dict, dict]:
    """Each shared layer's locks now, and every count they name at the end of each day since `since`
    (None before the count existed), so the page can show a count going down."""
    import check_layers as cl
    table = cl.table()
    days = git("log", "--first-parent", f"--since={since}", "--format=%H %cd", "--date=short", "HEAD").splitlines()
    last = {}
    for line in days:  # newest first: the first commit seen for a day is its last
        sha, day = line.split()
        last.setdefault(day, sha)
    series = sorted(last.items())
    texts = {}
    counts, out = {}, {}
    for layer, rows in table.items():
        entry = []
        for lock in rows:
            names = []
            for file, name in lock.get("counts", ()):
                key = f"{file}:{name}"
                names.append(key)
                if key not in counts:
                    hist = []
                    for day, sha in series:
                        if (sha, file) not in texts:
                            texts[sha, file] = at(sha, file)
                        text = texts[sha, file]
                        hist.append(cl.total(text, file, name) if text is not None else None)
                    counts[key] = {"name": name, "file": file, "now": cl.count_of(file, name), "hist": hist}
            entry.append({"how": lock["how"], "bypass": lock["bypass"], "next": lock.get("next", ""),
                          "reason": lock.get("reason", ""), "macro": lock.get("macro", ""), "counts": names})
        out[layer] = entry
    return out, {"days": [d for d, _ in series], "counts": counts}


def theme(pr: dict) -> str:
    for name, scope, words in THEMES:
        if re.search(words, pr["t"], re.I) and name == "Measurements":
            return name
    for name, scope, words in THEMES:
        if set(pr.get("p", ())) & set(scope):
            return name
    for name, scope, words in THEMES:
        if re.search(words, pr["t"], re.I):
            return name
    return "Fixes and other"


def fetch_prs(path: Path) -> None:
    """Writes every merged pull request into r2 to `path` (needs the gh CLI)."""
    out, page = [], 1
    while True:
        r = json.loads(subprocess.run(
            ["gh", "api", "-X", "GET", "search/issues", "-f", "q=repo:BrorH/pycauset is:pr is:merged base:r2",
             "-f", "per_page=100", "-f", f"page={page}", "-f", "sort=created", "-f", "order=asc"],
            capture_output=True, text=True, check=True).stdout)
        for it in r["items"]:
            body = it.get("body") or ""
            out.append({"n": it["number"], "t": it["title"], "d": (it.get("closed_at") or "")[:10],
                        "p": sorted({int(x) for x in re.findall(r"Part of #(\d+)", body)})})
        if len(r["items"]) < 100 or page == 10:
            break
        page += 1
    path.write_text(json.dumps(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prs", help="merged PRs (JSON); fetched with gh when the file does not exist")
    ap.add_argument("--since", default="2026-12-24", help="the map's first day: gaps and counts compare to it")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = (ROOT / MAP).read_text(encoding="utf-8")
    base = json.loads((HERE / "engine.json").read_text())
    comps, edges = base["components"], base["edges"]
    added = add_files(comps, file_index(text))
    ids = {c["id"] for c in comps}
    edges = [e for e in edges if e[0] in ids and e[1] in ids]
    first = git("log", "--first-parent", "--reverse", f"--since={a.since}", "--format=%H", "HEAD").split()[0]
    old = at(first, MAP)
    gaps = compare_gaps(gaps_of(old) if old and "## 9. Known gaps" in old else [], gaps_of(text))
    prs = []
    if a.prs:
        p = Path(a.prs)
        if not p.exists():
            fetch_prs(p)
        prs = json.loads(p.read_text())
        for pr in prs:
            pr["th"] = theme(pr)
    states = {}
    for n in SCOPE:
        try:
            r = subprocess.run(["gh", "api", f"repos/BrorH/pycauset/issues/{n}", "--jq", ".state"],
                               capture_output=True, text=True, timeout=30)
            states[n] = r.stdout.strip() or "unknown"
        except (OSError, subprocess.SubprocessError):
            states[n] = "unknown"
    lk, trend = locks(a.since)
    head = git("log", "-1", "--format=%h %cd", "--date=short").split()
    data = {"built": {"commit": head[0], "date": head[1], "since": a.since}, "components": comps, "edges": edges,
            "routines": routines(), "gaps": gaps, "locks": lk, "trend": trend, "prs": prs, "scope": SCOPE,
            "scope_state": states, "added_files": added}
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    shutil.copy(HERE / "index.html", out / "index.html")
    print(f"{len(comps)} parts ({len(added)} from the file index), {len(edges)} connections, "
          f"{len(data['routines'])} routines, {len(gaps)} gaps, {len(prs)} PRs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
