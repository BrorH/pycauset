"""A sampling profiler for the Windows build: where does one thread of a Python process spend its time?

    python tools/win_sampler.py PID THREAD_ID SECONDS [DEPTH]

It suspends the thread every 2 ms, walks its stack (dbghelp) and prints the share of samples per
leaf module, per leaf function, per function anywhere on the stack, and the commonest stacks of
the first leaves. Run it as a second process (inside the profiled process the sampler would only
ever see the main thread waiting for the GIL); the profiled script starts it on itself:

    import os, subprocess, sys, threading
    me = [str(os.getpid()), str(threading.get_native_id())]
    p = subprocess.Popen([sys.executable, "tools/win_sampler.py", *me, "5"])
    while p.poll() is None:
        for _ in range(1000):
            work()

Function names need the engine's PDBs: a second build directory with `-DCMAKE_CXX_FLAGS="/Zi /EHsc"`
and `/DEBUG /OPT:REF /OPT:ICF` as CMAKE_SHARED_LINKER_FLAGS and CMAKE_MODULE_LINKER_FLAGS (the same
optimization as the Release build), its `_pycauset.pyd` and `pycauset_core.dll` in a copy of the
package on PYTHONPATH. Without PDBs the names are the nearest exported symbols: right for the
system DLLs, misleading inside the engine. Identical functions are folded by the linker, so a name
may stand for another function with the same code.
"""

from __future__ import annotations

import collections
import ctypes
import ctypes.wintypes as wt
import sys
import time


class SymbolInfo(ctypes.Structure):
    _fields_ = [("SizeOfStruct", wt.ULONG), ("TypeIndex", wt.ULONG), ("Reserved", ctypes.c_uint64 * 2),
                ("Index", wt.ULONG), ("Size", wt.ULONG), ("ModBase", ctypes.c_uint64), ("Flags", wt.ULONG),
                ("Value", ctypes.c_uint64), ("Address", ctypes.c_uint64), ("Register", wt.ULONG), ("Scope", wt.ULONG),
                ("Tag", wt.ULONG), ("NameLen", wt.ULONG), ("MaxNameLen", wt.ULONG), ("Name", ctypes.c_char * 512)]


class ModuleInfo(ctypes.Structure):
    _fields_ = [("SizeOfStruct", wt.DWORD), ("BaseOfImage", ctypes.c_uint64), ("ImageSize", wt.DWORD),
                ("TimeDateStamp", wt.DWORD), ("CheckSum", wt.DWORD), ("NumSyms", wt.DWORD), ("SymType", wt.DWORD),
                ("ModuleName", ctypes.c_char * 32), ("ImageName", ctypes.c_char * 256),
                ("LoadedImageName", ctypes.c_char * 256), ("pad", ctypes.c_char * 2048)]


class Address(ctypes.Structure):
    _fields_ = [("Offset", ctypes.c_uint64), ("Segment", wt.WORD), ("Mode", ctypes.c_int)]


class StackFrame(ctypes.Structure):
    _fields_ = [("AddrPC", Address), ("AddrReturn", Address), ("AddrFrame", Address), ("AddrStack", Address),
                ("AddrBStore", Address), ("FuncTableEntry", ctypes.c_void_p), ("Params", ctypes.c_uint64 * 4),
                ("Far", wt.BOOL), ("Virtual", wt.BOOL), ("Reserved", ctypes.c_uint64 * 3),
                ("KdHelp", ctypes.c_byte * 256)]


# The x64 CONTEXT: 1232 bytes, 16-byte aligned; the fields read here by offset.
CONTEXT_BYTES, CONTEXT_FLAGS, CONTEXT_RSP, CONTEXT_RBP, CONTEXT_RIP = 1232, 0x30, 0x98, 0xA0, 0xF8
CONTEXT_FULL = 0x10000B
MACHINE_AMD64, ADDR_MODE_FLAT = 0x8664, 3


def main() -> None:
    if sys.platform != "win32":
        sys.exit("win_sampler.py runs on Windows only")
    pid, tid, seconds = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    depth = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    dbg = ctypes.WinDLL("dbghelp", use_last_error=True)
    k.OpenProcess.restype = wt.HANDLE
    k.OpenThread.restype = wt.HANDLE
    process = k.OpenProcess(0x1F0FFF, False, pid)
    thread = k.OpenThread(0x1F03FF, False, tid)
    if not process or not thread:
        sys.exit(f"cannot open process {pid} / thread {tid}: error {ctypes.get_last_error()}")
    dbg.SymSetOptions(0x2 | 0x4 | 0x10)  # undecorated names, deferred loads, line information
    dbg.SymInitialize.argtypes = [wt.HANDLE, ctypes.c_char_p, wt.BOOL]
    if not dbg.SymInitialize(process, None, True):
        sys.exit("SymInitialize failed")
    dbg.SymFromAddr.argtypes = [wt.HANDLE, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(SymbolInfo)]
    dbg.SymGetModuleInfo64.argtypes = [wt.HANDLE, ctypes.c_uint64, ctypes.POINTER(ModuleInfo)]
    dbg.StackWalk64.argtypes = [wt.DWORD, wt.HANDLE, wt.HANDLE, ctypes.POINTER(StackFrame)] + [ctypes.c_void_p] * 5
    k.GetThreadContext.argtypes = [wt.HANDLE, ctypes.c_void_p]
    table_access = ctypes.cast(dbg.SymFunctionTableAccess64, ctypes.c_void_p)
    module_base = ctypes.cast(dbg.SymGetModuleBase64, ctypes.c_void_p)

    names: dict[int, tuple[str, str]] = {}

    def name(addr: int) -> tuple[str, str]:
        if addr not in names:
            info = SymbolInfo()
            info.SizeOfStruct, info.MaxNameLen = 88, 500
            displacement = ctypes.c_uint64()
            module = ModuleInfo()
            mod = "?"
            for size in (ctypes.sizeof(ModuleInfo), 584, 572):  # the struct's sizes across dbghelp versions
                module.SizeOfStruct = size
                if dbg.SymGetModuleInfo64(process, addr, ctypes.byref(module)):
                    mod = module.ModuleName.decode()
                    break
            found = dbg.SymFromAddr(process, addr, ctypes.byref(displacement), ctypes.byref(info))
            names[addr] = (mod, info.Name.decode(errors="replace") if found else "?")
        return names[addr]

    raw = ctypes.create_string_buffer(CONTEXT_BYTES + 16)
    ctx = (ctypes.addressof(raw) + 15) & ~15
    leaf, inclusive, stacks = collections.Counter(), collections.Counter(), collections.Counter()
    samples = 0
    end = time.time() + seconds
    while time.time() < end:
        time.sleep(0.002)
        if k.SuspendThread(thread) == 0xFFFFFFFF:
            break
        ctypes.memset(ctx, 0, CONTEXT_BYTES)
        ctypes.c_uint32.from_address(ctx + CONTEXT_FLAGS).value = CONTEXT_FULL
        pcs = []
        if k.GetThreadContext(thread, ctx):
            frame = StackFrame()
            registers = ((frame.AddrPC, CONTEXT_RIP), (frame.AddrFrame, CONTEXT_RBP), (frame.AddrStack, CONTEXT_RSP))
            for field, offset in registers:
                field.Offset, field.Mode = ctypes.c_uint64.from_address(ctx + offset).value, ADDR_MODE_FLAT
            for _ in range(depth):
                ok = dbg.StackWalk64(MACHINE_AMD64, process, thread, ctypes.byref(frame), ctx, None, table_access,
                                     module_base, None)
                if not ok or frame.AddrPC.Offset == 0:
                    break
                pcs.append(frame.AddrPC.Offset)
        k.ResumeThread(thread)
        if not pcs:
            continue
        samples += 1
        frames = [name(pc) for pc in pcs]
        leaf[frames[0]] += 1
        for f in set(frames):
            inclusive[f] += 1
        stacks[tuple(frames[:6])] += 1
    if not samples:
        sys.exit("no samples")

    def share(count: int) -> str:
        return f"{100 * count / samples:5.1f}%"

    print(f"{samples} samples")
    by_module = collections.Counter()
    for (mod, _), count in leaf.items():
        by_module[mod] += count
    print("-- leaf, by module")
    for mod, count in by_module.most_common(10):
        print(f"  {share(count)}  {mod}")
    print("-- leaf functions")
    for (mod, sym), count in leaf.most_common(25):
        print(f"  {share(count)}  {mod}!{sym[:140]}")
    print("-- functions anywhere on the stack")
    for (mod, sym), count in inclusive.most_common(35):
        print(f"  {share(count)}  {mod}!{sym[:140]}")
    print("-- commonest stacks of the first leaves (leaf first)")
    for (_, sym), _ in leaf.most_common(6):
        for stack, count in collections.Counter({s: c for s, c in stacks.items() if s[0][1] == sym}).most_common(2):
            print(f"  {share(count)}  " + " <- ".join(f"{m}!{s[:70]}" for m, s in stack))


if __name__ == "__main__":
    main()
