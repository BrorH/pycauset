"""The Windows half of the door census (/mnt/project-files/analysis/shared-layers-verdict/proof): every use of every door, as MSVC sees it.

    door_census.py TREE DOORS OUT      (run in the MSVC environment by jobs/door_census.sh)

TREE is a configured copy of the engine (build/census/compile_commands.json). Each pass marks one class of doors with
[[deprecated("DOOR ...")]], compiles every unit without optimising and keeps its C4996 lines; the pass `os` also names the
operating system's file calls (#pragma deprecated, C4995). `active` keeps the lines each unit's preprocessor let through."""
import json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

tree, doors, out = (os.path.abspath(p) for p in sys.argv[1:4])
os.makedirs(out, exist_ok=True)
units = json.load(open(tree + "/build/census/compile_commands.json"))
units = [u for u in units if re.search(r"[\\/]src[\\/]", u["file"]) and "_deps" not in u["file"]]
D = [line.rstrip("\n").split("\t") for line in open(doors, encoding="utf8") if line.strip()]
OS = ("ReadFile ReadFileEx ReadFileScatter WriteFile WriteFileEx WriteFileGather MapViewOfFile MapViewOfFileEx MapViewOfFile3 "
      "CreateFileMappingW CreateFileMappingA CreateFileW CreateFileA UnmapViewOfFile FlushViewOfFile FlushFileBuffers "
      "PrefetchVirtualMemory VirtualAlloc DuplicateHandle DeviceIoControl fopen fread fwrite _open _read _write ifstream ofstream fstream").split()
# doors that exist on Windows only (not in the list made on Linux): name after name, on their declaration lines
WIN_ONLY = [("include/pycauset/core/MemoryMapper.hpp", r"void\*\s+(hFile_|hMapping_);")]


def mark(classes):
    for d in ("src", "include"):
        shutil.rmtree(f"{tree}/{d}")
        shutil.copytree(f"{tree}/../plain/{d}", f"{tree}/{d}")
    at = {}
    for r in D:
        if r[0] in classes:
            f, line, col = r[2].rsplit(":", 2)
            at.setdefault(f, {})[(int(line), int(col))] = r[4].split("::")[-1]
    n = 0
    for f, x in at.items():
        rows = open(f"{tree}/{f}", encoding="utf8", newline="").read().split("\n")
        for (line, col), name in sorted(x.items(), reverse=True):
            s = rows[line - 1].encode()
            assert s[col - 1 : col - 1 + len(name)] == name.encode(), (f, line, name, s)
            rows[line - 1] = (s[: col - 1 + len(name)] + f' [[deprecated("DOOR {f}:{line}:{col} {name}")]]'.encode() + s[col - 1 + len(name) :]).decode()
            n += 1
        open(f"{tree}/{f}", "w", encoding="utf8", newline="").write("\n".join(rows))
    if "raw" in classes:
        for f, rx in WIN_ONLY:
            t = open(f"{tree}/{f}", encoding="utf8", newline="").read()
            t, k = re.subn(rx, lambda m: m[0][:-1] + f' [[deprecated("DOOR {f}:0:0 {m[1]}")]];', t)
            n += k
            open(f"{tree}/{f}", "w", encoding="utf8", newline="").write(t)
    print("marked", n, flush=True)


def args_of(u):
    a = u.get("arguments") or re.findall(r'(?:"[^"]*"|\\"|[^\s"])+', u["command"])
    a = [x.replace('\\"', "\0").replace('"', "").replace("\0", '"') if "arguments" not in u else x for x in a]
    i = next(k for k, x in enumerate(a) if x.lower().endswith("cl.exe"))
    return [x for x in a[i:] if not re.match(r"[/-](Fo|Fd|O2|Ob|c$|wd4996|wd4995|showIncludes|FS|Zi|W\d|MP)", x)]


def run(u, extra):
    return subprocess.run(args_of(u) + extra, cwd=u["directory"], capture_output=True, text=True, errors="replace")


def compile_all(name, extra=()):
    os.makedirs(f"{out}/{name}", exist_ok=True)

    def job(k):
        u = units[k]
        r = run(u, ["/c", "/Od", "/W1", "/w14996", "/w14995", f"/Fo{tree}/o{k}.obj", *extra])
        keep = dict.fromkeys(x for x in (r.stdout + r.stderr).splitlines() if "C4996" in x or "C4995" in x or " error " in x)
        short = re.sub(r"[\\/:]", "_", os.path.relpath(u["file"], tree))
        open(f"{out}/{name}/{short}.txt", "w", encoding="utf8").write("\n".join(keep) + "\n")
        if os.path.exists(f"{tree}/o{k}.obj"):
            os.remove(f"{tree}/o{k}.obj")
        return short, r.returncode, len(keep)

    with ThreadPoolExecutor(4) as p:
        res = list(p.map(job, range(len(units))))
    print(name, len(res), "units;", sum(x[2] for x in res), "lines; failed:", [x[0] for x in res if x[1]], flush=True)


def active():
    def job(k):
        r = run(units[k], ["/E", "/w"])
        seen, f, line = {}, None, 0
        for x in r.stdout.splitlines():
            m = re.match(r'#line (\d+) "(.*)"', x)
            if m:
                p = os.path.normcase(os.path.abspath(os.path.join(units[k]["directory"], m[2].replace("\\\\", "\\"))))
                f, line = (p[len(tree) + 1 :].replace("\\", "/") if p.startswith(os.path.normcase(tree)) else None), int(m[1])
                continue
            if f and x.strip():
                seen.setdefault(f, set()).add(line)
            line += 1
        return seen

    allof = {}
    with ThreadPoolExecutor(4) as p:
        for s in p.map(job, range(len(units))):
            for f, x in s.items():
                allof.setdefault(f, set()).update(x)
    json.dump({f: sorted(x) for f, x in sorted(allof.items())}, open(out + "/active.json", "w"))
    print("active lines in", len(allof), "files", flush=True)


open(tree + "/os_calls.h", "w").write("".join(f"#pragma deprecated({n})\n" for n in OS))
mark([])
active()
compile_all("os", [f"/FI{tree}/os_calls.h"])
mark(["raw", "element"])
compile_all("raw_element")
mark(["bulk"])
compile_all("bulk")
