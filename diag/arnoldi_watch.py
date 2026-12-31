"""Pytest plugin (diagnostic, never to be merged): every second the running case, the engine's pressure level,
the memory and I/O stall, bytes read and written, free memory and dirty data; native stacks of a case past 60 s."""
import os, subprocess, sys, threading, time
import pycauset as pc

now = {"case": "-", "t": time.time(), "dumped": False}


def pytest_runtest_logstart(nodeid, location):
    now.update(case=nodeid.split("[")[-1].rstrip("]"), t=time.time(), dumped=False)


def io():
    return {k: int(v) for k, v in (l.split(": ") for l in open("/proc/self/io"))}


def psi(kind):
    return [int(l.split("total=")[1]) for l in open(f"/proc/pressure/{kind}")]


def mem():
    m = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo")}
    return f"avail={m['MemAvailable']} dirty={m['Dirty'] + m['Writeback']}"


def lvl():
    m = pc._native._memory_pressure()
    return (f"level={m['level']} stall={m['stall']:.2f}/{m['full_stall']:.2f} passes={m['passes']} pauses={m['pauses']} "
            f"throttled={int(m['throttled'])}")


def loop():
    out = open(os.environ["WATCH_LOG"], "a", buffering=1)
    a, p, q, t = io(), psi("memory"), psi("io"), time.time()
    t0 = t
    while True:
        time.sleep(1)
        b, r, s, u = io(), psi("memory"), psi("io"), time.time()
        d = u - t
        out.write(f"{u - t0:5.0f}s {now['case']:<24} {lvl()} "
                  f"mem_some={(r[0] - p[0]) / d / 1e4:.0f}% mem_full={(r[1] - p[1]) / d / 1e4:.0f}% io_some={(s[0] - q[0]) / d / 1e4:.0f}% "
                  f"read={(b['read_bytes'] - a['read_bytes']) / d / 1e6:.0f}MB/s write={(b['write_bytes'] - a['write_bytes']) / d / 1e6:.0f}MB/s {mem()}\n")
        a, p, q, t = b, r, s, u
        if u - now["t"] > 60 and not now["dumped"]:
            now["dumped"] = True
            out.write(f"HANG in {now['case']}\n")
            subprocess.Popen(["sudo", "gdb", "-p", str(os.getpid()), "-batch", "-ex", "set pagination off", "-ex", "thread apply all bt 25"],
                             stdout=open(os.environ["WATCH_LOG"] + ".stacks", "w"), stderr=subprocess.DEVNULL)
        if u - now["t"] > 85:
            os._exit(9)


threading.Thread(target=loop, daemon=True).start()
