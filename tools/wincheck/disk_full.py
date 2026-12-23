"""PR 626's disk-full questions on a small NTFS volume (Windows; tools/wincheck/vhd.py makes it).

    python disk_full.py TREE VOL SAVE_DIR [--n1 13700] [--n2 12250]

fill: process 1 opens a fresh file-backed float64 result on VOL (about 1.5 GB at n1, mapped
      writes), then a second program fills VOL to ENOSPC, then process 1 writes every element
      (integers 1..1000, so a lost page reads as a wrong sum), flushes, sums it with explicit
      (disk) reads, saves it to SAVE_DIR (another drive) and exits; a fresh process loads that
      copy and checks it. Reports exit codes (0xC0000006 = in-page error), exceptions and sums.
two:  two processes each open a fresh result of about 1.2 GB (n2) on VOL: is the second refused
      at its open? Then both write every element, flush and sum by disk reads.
"""

import os
import shutil
import subprocess
import sys
import time

TREE, VOL, SAVE = (os.path.abspath(x) for x in sys.argv[1:4])
args = sys.argv[4:]
n1 = int(args[args.index("--n1") + 1]) if "--n1" in args else 13700
n2 = int(args[args.index("--n2") + 1]) if "--n2" in args else 12250


def code(c):
    c &= 0xFFFFFFFF
    return f"{c} (0x{c:08X}{' EXCEPTION_IN_PAGE_ERROR' if c == 0xC0000006 else ''}{' ACCESS_VIOLATION' if c == 0xC0000005 else ''})"


def free():
    return f"{shutil.disk_usage(VOL).free / 2**20:.0f} MiB free on {VOL}"


if "--child" in args:
    role = args[args.index("--child") + 1]
    sys.path.insert(0, os.path.join(TREE, "python"))
    import pycauset as pc

    import numpy as np

    nat = pc._native
    if role == "check":
        B = pc.load(os.path.join(SAVE, "saved.pycauset"))
        print(f"CHECK sum {float(pc.sum(B)):.0f}", flush=True)
        sys.exit(0)
    n = int(role.split(":")[1])
    pc.set_backing_dir(VOL)
    nat._set_explicit_writes(0)  # the mapped route
    try:
        A = pc.zeros((n, n), dtype=pc.float64, storage="disk")
        A[n - 1, n - 1] = 1.0  # (a pending zeros is no file yet: one write makes it one)
        print(f"OPENED {8 * n * n / 2**30:.2f} GiB; {free()}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"REFUSED {type(e).__name__}: {str(e)[:400]}", flush=True)
        sys.exit(3)
    sys.stdin.readline()
    want, t = 0.0, time.perf_counter()
    panel = max(1, (64 << 20) // (8 * n))
    cols = np.arange(n, dtype=np.uint64)
    try:
        for r0 in range(0, n, panel):
            rows = np.arange(r0, min(n, r0 + panel), dtype=np.uint64)[:, None]
            v = (((rows * np.uint64(n) + cols) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)) % np.uint64(1000) + 1
            v = v.astype(np.float64)
            A[r0 : r0 + len(rows), :] = v
            want += float(v.sum())
        print(f"WROTE in {time.perf_counter() - t:.1f} s; {free()}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"WRITE RAISED {type(e).__name__}: {str(e)[:400]}", flush=True)
        sys.exit(4)
    for what, fn in (("flush", nat._write_behind_flush_now),):
        try:
            fn()
            print(f"{what} ok; {free()}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{what} RAISED {type(e).__name__}: {str(e)[:400]}", flush=True)
    try:
        nat._set_explicit_reads(2, 0)
        got = float(pc.sum(A))
        print(f"DISK SUM {'ok' if got == want else 'WRONG'}: {got:.0f} want {want:.0f}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"DISK SUM RAISED {type(e).__name__}: {str(e)[:400]}", flush=True)
    if role.startswith("fill"):
        try:
            pc.save(A, os.path.join(SAVE, "saved.pycauset"))
            print(f"SAVED to {SAVE}; WANT {want:.0f}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"SAVE RAISED {type(e).__name__}: {str(e)[:400]}", flush=True)
    del A
    print("CLOSED", flush=True)
    sys.exit(0)


def child(role):
    return subprocess.Popen(
        [sys.executable, __file__, TREE, VOL, SAVE, "--child", role],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def fill():
    k, blk = 0, os.urandom(8 << 20)
    try:
        with open(os.path.join(VOL, "fill.bin"), "wb") as h:
            while True:
                h.write(blk)
                h.flush()
                k += len(blk)
    except OSError:
        pass
    try:  # the last few MB in small pieces
        with open(os.path.join(VOL, "fill2.bin"), "wb") as h:
            while True:
                h.write(blk[:65536])
                h.flush()
                k += 65536
    except OSError as e:
        last = e
    return k, last


def rest(p, timeout=1200):
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, _ = p.communicate()
        out += "\n(TIMED OUT: killed)"
    return out


os.makedirs(SAVE, exist_ok=True)
print(f"== fill: n = {n1:,} ({8 * n1 * n1 / 2**30:.2f} GiB); {free()}", flush=True)
p = child(f"fill:{n1}")
first = p.stdout.readline().strip()
print("  process 1:", first, flush=True)
if first.startswith("OPENED"):
    k, e = fill()
    print(f"  a second program filled {k / 2**20:.0f} MiB until {e!r}; {free()}", flush=True)
    p.stdin.write("go\n")
    p.stdin.flush()
out = rest(p)
print("  process 1:", out.replace("\n", "\n  process 1: ").rstrip(), flush=True)
print(f"  process 1 exit code {code(p.returncode)}", flush=True)
for f in ("fill.bin", "fill2.bin"):
    try:
        os.remove(os.path.join(VOL, f))
    except OSError:
        pass
if os.path.exists(os.path.join(SAVE, "saved.pycauset")):
    c = subprocess.run([sys.executable, __file__, TREE, VOL, SAVE, "--child", "check"], capture_output=True, text=True)
    print(f"  fresh process: {c.stdout.strip()} {c.stderr.strip()[-300:]} exit {code(c.returncode)}", flush=True)
    os.remove(os.path.join(SAVE, "saved.pycauset"))
print(f"  left on the volume: {os.listdir(VOL)}; {free()}", flush=True)

print(f"\n== two: n = {n2:,} ({8 * n2 * n2 / 2**30:.2f} GiB) each; {free()}", flush=True)
p1 = child(f"two:{n2}")
l1 = p1.stdout.readline().strip()
print("  process 1:", l1, flush=True)
p2 = child(f"two:{n2}")
l2 = p2.stdout.readline().strip()
print("  process 2:", l2, flush=True)
for p in (p1, p2):
    try:
        p.stdin.write("go\n")
        p.stdin.flush()
    except OSError:  # (it exited: refused)
        pass
for name, p in (("process 1", p1), ("process 2", p2)):
    out = rest(p)
    print(f"  {name}:", out.replace("\n", f"\n  {name}: ").rstrip(), flush=True)
    print(f"  {name} exit code {code(p.returncode)}", flush=True)
print(f"  left on the volume: {os.listdir(VOL)}; {free()}", flush=True)
