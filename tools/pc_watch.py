"""Show a run's log live in a terminal window of its own on the Windows PC.

    python tools/pc_watch.py LOG [--title T] --run CMD ...   starts CMD (its output to LOG) and opens the window
    python tools/pc_watch.py LOG [--title T]                 opens a window that follows LOG
    python tools/pc_watch.py LOG --here                      follows LOG in this console

The window prints the file as it grows. benchmarks/residency.py prints each measurement's code as
`>>>` lines before running it, so the window reads like an interactive session: the statements,
then their output and timing. PyCauset's progress line ("pycauset save: writing [####--] 75% ...
~2 s left") is redrawn in place, fitted to the window's width.

The progress line moves only if the run draws it as a bar: a run whose stderr is a file writes it
as a plain line once a minute (PYCAUSET_PROGRESS=log, the default there). `--run` starts the
command with PYCAUSET_PROGRESS=bar and unbuffered Python output; a run started by hand needs
`PYCAUSET_PROGRESS=bar` set for a live bar.

The window closes itself once the run is over: nothing new in the files for --close-after minutes
(10 by default; 0 keeps it open) and, on Windows, no process still holding them open for writing
(a quiet step of a run still going does not close it). Closing the window does not touch the run.
Start it before or after the run: until LOG exists it waits with no window, and the window opens
when the run starts writing.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time

BAR = re.compile(r"^pycauset .*\[[#-]+\]\s+(\d+%)?")  # a progress line: drawn in place, one line
TERMINATOR = re.compile(r"(\r\n|\n|\r)")


class Screen:
    """Writes the followed text; progress lines (ended by \\r or \\n) overwrite each other on one row.

    A read can end in the middle of a line, and a bar frame ("\\rpycauset ...   ") has no end of its
    own until the next frame's \\r: the text after the last line end is held as `tail`. A bar tail
    is drawn at once (it is the newest frame) and drawn again when more of it comes; any other tail
    is printed once the file has been still for a moment.
    """

    def __init__(self) -> None:
        self.tail = ""
        self.on_bar = False
        self.drawn = ""

    def draw_bar(self, line: str) -> None:
        if self.on_bar and line == self.drawn:
            return
        self.drawn = line
        width = max(20, shutil.get_terminal_size((120, 30)).columns - 1)  # a wider line wraps and \r
        if len(line) > width:  # then redraws only its last row; the name's padding goes first
            line = re.sub(r" {2,}", "  ", line)
        sys.stdout.write("\r" + line[:width].ljust(width))
        self.on_bar = True

    def erase_bar(self) -> None:
        if self.on_bar:
            width = max(20, shutil.get_terminal_size((120, 30)).columns - 1)
            sys.stdout.write("\r" + " " * width + "\r")
            self.on_bar = False

    def line(self, piece: str) -> None:
        line = piece.rstrip()
        if not line:  # the engine's erase at the end of a call ("\r   ...   \r"), or a blank line
            self.erase_bar()
        elif BAR.match(line):
            self.draw_bar(line)
        else:
            sys.stdout.write(("\n" if self.on_bar else "") + line + "\n")
            self.on_bar = False

    def feed(self, text: str) -> None:
        pieces = TERMINATOR.split(self.tail + text)
        self.tail = pieces.pop()  # after the last line end (maybe ""): not complete yet
        for piece in pieces:
            if piece and not TERMINATOR.fullmatch(piece):
                self.line(piece)
        if BAR.match(self.tail):
            self.draw_bar(self.tail.rstrip())
        sys.stdout.flush()

    def still(self) -> None:
        """The file has not grown for a while: a held line that is not a bar is shown now."""
        if self.tail and not BAR.match(self.tail):
            self.line(self.tail)
            self.tail = ""
            sys.stdout.flush()


def held_for_writing(path: str) -> bool:
    """Whether a process has `path` open for writing (Windows: an open that refuses to share
    writing fails then). False where that cannot be told: elsewhere, the idle time decides alone."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    generic_read, share_read_delete, open_existing = 0x80000000, 0x1 | 0x4, 3
    h = k32.CreateFileW(path, generic_read, share_read_delete, None, open_existing, 0, None)
    if h in (None, wintypes.HANDLE(-1).value):
        return ctypes.get_last_error() == 32  # ERROR_SHARING_VIOLATION: someone writes it
    k32.CloseHandle(h)
    return False


def follow(paths: list, close_after: float) -> None:
    pos = dict.fromkeys(paths, 0)
    screen = Screen()
    last_growth = time.monotonic()
    while True:
        grew = False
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
                pos[path] += len(data)
                screen.feed(data.decode("utf-8", "replace"))
                grew = True
        now = time.monotonic()
        if grew:
            last_growth = now
        elif now - last_growth > 2.0:
            screen.still()
            if close_after > 0 and now - last_growth > close_after * 60:
                if not any(held_for_writing(p) for p in paths if os.path.exists(p)):
                    screen.erase_bar()
                    print(f"\nnothing new for {close_after:g} min and the run is over: closing", flush=True)
                    time.sleep(3)
                    return
                last_growth = now - close_after * 60 + 60  # still written to: ask again in a minute
        time.sleep(0.25)


def start_run(log: str, cmd: list) -> None:
    """Starts cmd with its stdout and stderr in log, the progress as a bar, apart from any window."""
    env = dict(os.environ)
    env.setdefault("PYCAUSET_PROGRESS", "bar")
    env.setdefault("PYTHONUNBUFFERED", "1")
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
    with open(log, "wb") as out:
        subprocess.Popen(
            cmd,
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            creationflags=flags,
            start_new_session=os.name != "nt",
        )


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
    ap.add_argument(
        "--close-after",
        type=float,
        default=10.0,
        help="minutes with nothing new, once the run is over, before the window closes (0: never)",
    )
    ap.add_argument(
        "--run",
        nargs=argparse.REMAINDER,
        default=None,
        help="the command to start, its output to LOG (everything after --run)",
    )
    ap.add_argument("--here", action="store_true")
    ap.add_argument("--wait", action="store_true", help=argparse.SUPPRESS)  # the hidden waiter
    a = ap.parse_args()
    if a.run:
        start_run(a.log, a.run)
    child = [
        sys.executable,
        os.path.abspath(__file__),
        os.path.abspath(a.log),
        "--title",
        a.title,
        "--close-after",
        str(a.close_after),
    ]
    also = ["--also", *map(os.path.abspath, a.also)] if a.also else []
    if a.here:
        os.system(f"title {a.title}") if os.name == "nt" else None
        print(f"following {a.log} (close this window any time; the run goes on)\n", flush=True)
        follow([a.log] + a.also, a.close_after)
    elif a.wait or os.path.exists(a.log):
        while not os.path.exists(a.log):
            time.sleep(2)
        flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
        subprocess.Popen([*child, "--here", *also], creationflags=flags)
    else:  # wait for the log with no window, then open one
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        subprocess.Popen([*child, "--wait", *also], creationflags=flags)


if __name__ == "__main__":
    main()
