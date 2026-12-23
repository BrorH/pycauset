"""A small NTFS volume on a VHDX (Windows, admin: diskpart), for disk-full checks.

    python vhd.py create PATH SIZE_MB LETTER     -> LETTER:\\ formatted NTFS, empty
    python vhd.py detach PATH
"""
import os
import subprocess
import sys
import tempfile


def diskpart(script):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(script)
    p = subprocess.run(["diskpart", "/s", f.name], capture_output=True, text=True)
    print(p.stdout[-1500:], p.stderr[-500:])
    if p.returncode:
        sys.exit(f"diskpart failed ({p.returncode})")


if sys.argv[1] == "create":
    path, mb, letter = os.path.abspath(sys.argv[2]), int(sys.argv[3]), sys.argv[4]  # (diskpart: a full path)
    diskpart(f"create vdisk file=\"{path}\" maximum={mb} type=fixed\nselect vdisk file=\"{path}\"\nattach vdisk\n"
             f"create partition primary\nformat fs=ntfs quick label=wcfull\nassign letter={letter}\n")
else:
    diskpart(f"select vdisk file=\"{os.path.abspath(sys.argv[2])}\"\ndetach vdisk\n")
