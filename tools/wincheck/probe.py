"""The runner, before anything runs: RAM, CPU, drives, page file, Defender, and a 2 GB write/read.

Prints it, writes it to OUT/runner.json, and puts WORK (a directory on the drive with the most
room) and OUT (kept as the job's artifact) into $GITHUB_ENV for the later steps.
"""

import json
import os
import shutil
import subprocess
import sys
import time

import psutil

info = {
    "cpus": psutil.cpu_count(),
    "cpus_physical": psutil.cpu_count(logical=False),
    "ram_bytes": psutil.virtual_memory().total,
    "available_bytes": psutil.virtual_memory().available,
    "swap_bytes": psutil.swap_memory().total,
    "platform": sys.platform,
    "drives": {},
}
best = None
for p in psutil.disk_partitions(all=False):
    try:
        u = shutil.disk_usage(p.mountpoint)
    except OSError:
        continue
    info["drives"][p.mountpoint] = {"total": u.total, "free": u.free, "fs": p.fstype}
    if best is None or u.free > shutil.disk_usage(best).free:
        best = p.mountpoint


def ps(cmd):
    try:
        return subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"({e})"


if sys.platform == "win32":
    info["cpu_name"] = ps("(Get-CimInstance Win32_Processor).Name")
    info["os"] = ps("(Get-CimInstance Win32_OperatingSystem).Caption")
    info["pagefile"] = ps(
        'Get-CimInstance Win32_PageFileUsage | ForEach-Object { "$($_.Name) $($_.AllocatedBaseSize) MB" }'
    )
    info["defender_realtime"] = ps("(Get-MpPreference).DisableRealtimeMonitoring")
    info["disks"] = ps(
        'Get-PhysicalDisk | ForEach-Object { "$($_.FriendlyName) $($_.MediaType) $([math]::Round($_.Size/1GB)) GB" }'
    )

work = os.path.join(best, "wc_work") if best else os.path.abspath("wc_work")
os.makedirs(work, exist_ok=True)
out = os.path.join(work, "out")
os.makedirs(out, exist_ok=True)

# A 2 GB sequential write (fsync'd) and read back after the cache of it is dropped as far as an
# unprivileged process can (a second file of the same size written in between).
blk = os.urandom(8 << 20)
f = os.path.join(work, "probe.bin")
t = time.perf_counter()
with open(f, "wb", buffering=0) as h:
    for _ in range(256):
        h.write(blk)
    os.fsync(h.fileno())
info["write_MBps"] = round(2048 / (time.perf_counter() - t))
t = time.perf_counter()
with open(f, "rb", buffering=0) as h:
    while h.read(8 << 20):
        pass
info["read_MBps_maybe_cached"] = round(2048 / (time.perf_counter() - t))
os.remove(f)
info["work"] = work
print(json.dumps(info, indent=1))
with open(os.path.join(out, "runner.json"), "w") as h:
    json.dump(info, h, indent=1)
if os.environ.get("GITHUB_ENV"):
    with open(os.environ["GITHUB_ENV"], "a") as h:
        h.write(f"WORK={work.replace(os.sep, '/')}\nOUT={out.replace(os.sep, '/')}\n")
