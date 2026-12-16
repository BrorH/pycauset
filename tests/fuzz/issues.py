"""File a fuzz run's findings as GitHub issues (the nightly workflow, .github/workflows/fuzz.yml).

    python -m tests.fuzz.issues fuzz-report/findings.json

One issue per finding signature (an operation and the kind of finding: `fuzz: np.sqrt: wrong`),
labelled `fuzz`, with up to five example cells. A signature with an issue already open is skipped;
one whose issue was closed gets a new issue (it came back). At most MAX_NEW issues a
run: the rest are in the run's summary and artifact. Needs `gh` and GH_TOKEN, GITHUB_REPOSITORY
(set in Actions, with GITHUB_SHA); GITHUB_RUN_URL, if set, is linked from each issue.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys

MAX_NEW = 10
LABEL = "fuzz"


def _gh(*args: str, body: dict | None = None) -> list | dict:
    cmd = ["gh", "api", *args]
    if body is not None:
        cmd += ["--input", "-"]
    out = subprocess.run(cmd, input=json.dumps(body) if body is not None else None, capture_output=True, text=True,
                         check=True).stdout
    return json.loads(out) if out.strip() else {}


def _open_titles(repo: str) -> set[str]:
    titles: set[str] = set()
    for page in range(1, 50):
        batch = _gh(f"repos/{repo}/issues?labels={LABEL}&state=open&per_page=100&page={page}")
        titles |= {i["title"] for i in batch}
        if len(batch) < 100:
            return titles
    return titles


def main(path: str) -> int:
    repo = os.environ["GITHUB_REPOSITORY"]
    with open(path) as f:
        report = json.load(f)
    run_url = os.environ.get("GITHUB_RUN_URL", "")
    with contextlib.suppress(subprocess.CalledProcessError):  # the label, once (it may exist)
        _gh(f"repos/{repo}/labels", body={"name": LABEL, "color": "d93f0b",
                                          "description": "Found by the nightly fuzz run (tests/fuzz)"})
    open_titles = _open_titles(repo)
    sha = os.environ.get("GITHUB_SHA", "")
    new = [f for f in report["findings"] if f"fuzz: {f['signature']}" not in open_titles]
    for g in new[:MAX_NEW]:
        lines = [f"The nightly fuzz run{f' ({run_url})' if run_url else ''} found this in {g['count']} case(s)"
                 f"{f' at {sha[:10]}' if sha else ''} (a case replays on that commit).",
                 "Cells (operation/dtype/structure/view/storage/values), the smallest case of each:", ""]
        for f in g["examples"]:
            c = f["case"]
            lines += [f"- `{c['op']}/{c['dtype']}{'x' + c['dtype2'] if c['dtype2'] else ''}/{c['structure']}"
                      f"{'x' + c['structure2'] if c['structure2'] else ''}/{c['view']}/{c['storage']}/{c['profile']}`,"
                      f" n = {c['n']}: {f['error']}",
                      f"  `PYTHONPATH=python python -m tests.fuzz.fuzz --repro {c['seed']}/{c['index']}`"]
        lines += ["", "Filed by tests/fuzz/issues.py; `--repro` prints the case and the worst element."]
        _gh(f"repos/{repo}/issues", body={"title": f"fuzz: {g['signature']}", "body": "\n".join(lines),
                                          "labels": [LABEL]})
    print(f"{len(report['findings'])} findings, {len(new)} without an open issue, {min(len(new), MAX_NEW)} filed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
