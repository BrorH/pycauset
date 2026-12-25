"""Show a run's log live in a terminal window of its own on the Windows PC.

    python tools/pc_watch.py LOG [--title T]    opens a new console window that follows LOG
    python tools/pc_watch.py LOG --here         follows LOG in this console

The window prints the file as it grows, byte for byte, so the carriage-return progress lines
("pycauset save: writing [####--] 75% ... ~2 s left") update in place. benchmarks/residency.py
prints each measurement's code as `>>>` lines before running it, so the window reads like an
interactive session: the statements, then their output and timing. Closing the window does not
touch the run. Start it before or after the run: until LOG exists it waits with no window, and the
window opens when the run starts writing.
"""

import argparse
import os
import re
import subprocess
import sys
import time

BAR = re.compile(r"^pycauset .*\[[#-]+\]\s+\d+%")  # a progress line: shown in place, one line
_on_bar = [False]


def show(text: str) -> None:
    """Print text; progress lines (whether they end in \r or \n) overwrite each other on one line."""
    for piece in re.split(r"(\r\n|\n|\r)", text):
        if piece in ("\r\n", "\n", "\r") or not piece:
            continue
        line = piece.rstrip()
        if BAR.match(line):
            sys.stdout.write("\r" + line[:150].ljust(150))
            _on_bar[0] = True
        else:
            sys.stdout.write(("\n" if _on_bar[0] else "") + line + "\n")
            _on_bar[0] = False
    sys.stdout.flush()


def follow(paths: list) -> None:
    pos = dict.fromkeys(paths, 0)
    while True:
        for path in paths:
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if size < pos[path]:
                pos[path] = 0
            if size > pos[path]:
                with open(path, "rb") as f:
                    f.seek(pos[path])
                    data = f.read(size - pos[path])
                    pos[path] = size
                show(data.decode("utf-8", "replace"))
        time.sleep(0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument(
        "--also",
        nargs="*",
        default=[],
        help="more files to follow in the same window (a run's stderr: the progress lines)",
    )
    ap.add_argument("--title", default="PyCauset run")
    ap.add_argument("--here", action="store_true")
    ap.add_argument("--wait", action="store_true", help=argparse.SUPPRESS)  # the hidden waiter
    a = ap.parse_args()
    if a.here:
        os.system(f"title {a.title}") if os.name == "nt" else None
        print(f"following {a.log} (close this window any time; the run goes on)\n", flush=True)
        follow([a.log] + a.also)
    elif a.wait or os.path.exists(a.log):
        while not os.path.exists(a.log):
            time.sleep(2)
        flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
        subprocess.Popen(
            [
                sys.executable,
                os.path.abspath(__file__),
                os.path.abspath(a.log),
                "--title",
                a.title,
                "--here",
                "--also",
                *map(os.path.abspath, a.also),
            ],
            creationflags=flags,
        )
    else:  # wait for the log with no window, then open one
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        subprocess.Popen(
            [
                sys.executable,
                os.path.abspath(__file__),
                os.path.abspath(a.log),
                "--title",
                a.title,
                "--wait",
                "--also",
                *map(os.path.abspath, a.also),
            ],
            creationflags=flags,
        )


if __name__ == "__main__":
    main()
