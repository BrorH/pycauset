"""Settings: the backing directory, the memory limit and reserve, and the IO traces."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

from .. import coercion as _coercion
from .. import context as _context
from .. import storage as _storage
from ..context import IO_OBS, native
from ..debug import debug
from ..warnings import PyCausetStorageWarning
from ..warnings import warn as _warn

_runtime = _storage.Runtime()

_DEFAULT_MEMORY_LIMIT = 0  # none; PYCAUSET_MEMORY_LIMIT's, when set (_from_env)
_DEFAULT_MEMORY_RESERVE = native._get_ram_safety_margin()


def init() -> None:
    """At import: one default backing directory for Python and the engine (the engine took the
    working directory at its first file-backed object, so after os.chdir the two disagreed).
    Not created until a file-backed object needs it. Leftovers of crashed runs are swept if it
    exists; this process's files are swept at exit. Then the environment's settings (`_from_env`)."""
    _from_env(os.environ)
    native._set_storage_root(str(_runtime.storage_root()))
    _runtime.initial_cleanup()
    _runtime.register_cleanup()


_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def _env_bytes(name: str, text: str) -> int:
    """`PYCAUSET_MEMORY_LIMIT`'s value: bytes, or a number with K, M, G or T (powers of 1024;
    `8G`, `512MiB`, `1.5G`, `4e9`), under set_memory_limit's rule: a whole number of bytes, not 0
    (the variable unset is no limit). The two disagreed: `4e9` was refused here and `0` meant no
    limit, against set_memory_limit(4e9) accepted and set_memory_limit(0) refused."""
    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]*)?(?:e[+]?[0-9]+)?)\s*([KMGT]?)(?:I?B)?\s*", text, re.IGNORECASE)
    if not m:
        raise ValueError(f"{name}={text!r}: expected a number of bytes, optionally with K, M, G or T (e.g. 8G)")
    number, unit = m.group(1), _UNITS[m.group(2).upper()]
    value = float(number) * unit if any(c in number for c in ".eE") else int(number) * unit
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{name}={text!r}: not a whole number of bytes")
        value = int(value)
    if value == 0:
        raise ValueError(f"{name}={text!r}: a limit of 0 bytes; leave it unset for no limit")
    return _coercion.byte_count(value, name)


def _progress_log_default() -> bool:
    """Whether progress goes to a log (plain lines a minute) rather than a terminal (the bar
    rewritten in place): stderr is not a terminal, and not a notebook's (which draws `\r`)."""
    if "ipykernel" in sys.modules:
        return False
    try:
        return not sys.stderr.isatty()
    except (AttributeError, ValueError):  # no stderr (pythonw), or a closed one
        return True


def _from_env(env: Any) -> None:
    """The settings a batch job gives through its environment, read once at import (a bad value
    raises, naming the variable: a job that ignored it would run with the wrong setting):
    `PYCAUSET_BACKING_DIR` (set_backing_dir; not created until needed),
    `PYCAUSET_MEMORY_LIMIT` (set_memory_limit; `8G`), `PYCAUSET_PROGRESS` (`off`, `bar`:
    rewritten in place, `log`: a plain line a minute; by default `bar` on a terminal or in a
    notebook, `log` when stderr is a file)."""
    root = env.get("PYCAUSET_BACKING_DIR", "").strip()
    if root:
        _runtime.set_default_root(Path(os.path.expandvars(root)))
    global _DEFAULT_MEMORY_LIMIT
    limit = env.get("PYCAUSET_MEMORY_LIMIT", "").strip()
    if limit:
        _DEFAULT_MEMORY_LIMIT = _env_bytes("PYCAUSET_MEMORY_LIMIT", limit)
        native._set_memory_limit(_DEFAULT_MEMORY_LIMIT)
    progress = env.get("PYCAUSET_PROGRESS", "").strip().lower()
    styles = {"off": (False, False), "0": (False, False), "bar": (True, False), "log": (True, True),
              "": (True, _progress_log_default()), "on": (True, _progress_log_default()),
              "1": (True, _progress_log_default())}
    if progress not in styles:
        raise ValueError(f"PYCAUSET_PROGRESS={progress!r}: expected off, bar or log")
    on, log = styles[progress]
    native._set_progress(on)
    native._set_progress_log(log)


def storage_root() -> Path:
    return _runtime.storage_root()


def set_backing_dir(path: str | Path) -> Path:
    """Set the directory of the files behind large matrices and vectors.

    Objects the memory budget has no room for live in automatically named files in this directory
    (default: `PYCAUSET_BACKING_DIR` when set, otherwise `.pycauset` in the working directory at
    import). They are deleted with their
    objects, and leftovers of crashed runs are swept at import.

    Parameters
    ----------
    path : str or Path
        The directory; created now if it does not exist.

    Returns
    -------
    Path
        The resolved directory.

    Raises
    ------
    FileExistsError
        `path` is an existing file.

    Notes
    -----
    Call it once, right after importing PyCauset and before creating large matrices: objects
    created earlier stay in the old directory (a `PyCausetStorageWarning` says so when this
    process has files there).

    Examples
    --------
    import pycauset as pc

    pc.set_backing_dir("pycauset_tmp")  # e.g. a scratch disk with room
    M = pc.zeros((5000, 5000), dtype=pc.int32)

    See Also
    --------
    set_memory_limit : a cap on the memory PyCauset may hold
    set_memory_reserve : RAM left free for the rest of the machine
    save : write a .pycauset file
    [[guides/Storage and Memory.md|Storage and Memory]]
    """
    new_root = Path(path).expanduser().resolve()

    try:
        old_root = _runtime.storage_root().resolve()
    except OSError:  # the old root cannot be created or resolved: nothing lives there
        old_root = None

    # Create the directory first: when that fails the call raises with the engine and Python
    # still agreeing on the old root.
    new_root = _runtime.set_storage_root(new_root)
    # Native code allocates backing files; configure it directly.
    native._set_storage_root(str(new_root))

    live = native._live_temp_files()
    if old_root is not None and new_root != old_root and _runtime.has_own_temp_files(old_root, live):
        _warn(
            "Changing the backing directory after matrices have been created can leave "
            "some objects backed by the old directory and may complicate cleanup. "
            "Prefer calling pycauset.set_backing_dir(...) immediately after import.",
            PyCausetStorageWarning,
        )

    debug(f"set_backing_dir -> {new_root}")
    return new_root


def get_memory_limit() -> int | None:
    """The memory limit: the most memory PyCauset may hold, or None when there is none.

    Returns
    -------
    int or None
        The limit in bytes; None (the default, unless `PYCAUSET_MEMORY_LIMIT` is set): the
        free memory less the reserve is the only bound.

    Examples
    --------
    import pycauset as pc

    assert pc.get_memory_limit() is None

    See Also
    --------
    set_memory_limit : a cap on the memory PyCauset may hold
    get_memory_reserve : the current memory reserve
    [[guides/Storage and Memory.md|Storage and Memory]]
    """
    limit = int(native._memory_limit())
    return limit or None


def set_num_threads(n: int) -> None:
    """Set the number of threads of PyCauset's thread pool and of OpenBLAS (one budget).

    One thread budget for the whole engine: `set_num_threads(n)` caps PyCauset's thread pool
    (element-wise, reductions, structured kernels) **and** OpenBLAS (matrix products and every
    LAPACK kernel: solve, inverse, eigen, SVD), OpenBLAS at most at the physical cores.

    Parameters
    ----------
    n : int
        The number of threads, at least 1. More than the machine's CPUs adds no parallelism (the
        pool has one worker per hardware thread) and makes every loop shorter than `n` run on one
        thread: that warns.

    Raises
    ------
    TypeError
        `n` is not an integer.
    ValueError
        `n` is below 1 or above 2**31 - 1 (OpenBLAS's count is a C int).

    Notes
    -----
    The default:

    * `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS` when set (then also the BLAS budget, as in an
      MPI / Slurm job with one thread per rank);
    * otherwise the CPUs this process may run on (the affinity mask, `taskset`, not the host's
      count) for PyCauset's own kernels, and the **physical cores** among them for OpenBLAS
      (matrix products and LAPACK kernels; hyperthread siblings counted once, as Intel MKL does).
      OpenBLAS gains nothing from a core's second hardware thread and its factorizations slow
      down on them: on a 10-core / 20-thread CPU, `solve` / `det` at n = 1024 ran 3x slower on
      20 threads than on 6, while PyCauset's own path-count product `C @ C` was fastest on all
      20. On a CPU without hyperthreading both counts are the same. The OpenBLAS count is set
      once and changes only through `set_num_threads`.

    `set_num_threads(n)` (or one of the variables) sets PyCauset's count to `n` and OpenBLAS's to
    `n` or the physical cores, whichever is fewer: past them OpenBLAS's workers oversubscribe the
    CPUs (qr at n = 1500 on a 4-core machine: 0.27 s on 4 threads, 3.2 s on 8; on a 10-core /
    20-thread CPU, 5.6 s on 19 or 20 threads against 0.19 s on 16).

    A forked child (`multiprocessing` with the fork start method) builds its own pool.

    Examples
    --------
    import os
    import pycauset as pc

    before = pc.get_num_threads()
    pc.set_num_threads(max(1, (os.cpu_count() or 2) // 2))  # half the cores
    pc.set_num_threads(before)

    See Also
    --------
    get_num_threads : the current thread count
    set_progress : the progress bar of long calls
    set_memory_reserve : RAM left free for the rest of the machine
    [[guides/Performance Guide.md|Performance Guide]]
    """
    # Checked here: 0 is not taken as 1 silently, -2 does not reach the binding's "incompatible
    # function arguments", and 2**40 is refused (every loop would run on one thread, and
    # OpenBLAS's int count would wrap).
    from ..coercion import as_count

    count = as_count(n, "set_num_threads: n")
    if not 1 <= count <= 2**31 - 1:
        raise ValueError(f"set_num_threads: n must be between 1 and 2**31 - 1, got {count}")
    import os

    cpus = os.cpu_count()
    if cpus is not None and count > cpus:
        from ..warnings import PyCausetPerformanceWarning

        _warn(
            f"set_num_threads({count}): this machine has {cpus} hardware threads; more threads "
            f"than that add no parallelism, and a loop of fewer than {count} items runs on one thread",
            PyCausetPerformanceWarning)
    native.set_num_threads(count)
    debug(f"set_num_threads -> {count}")


_DEFAULT_MEMORY_POOL = 256 * 1024**2


def set_memory_pool(limit: int | None) -> int:
    """Set how many bytes of freed result storage PyCauset keeps for reuse (the memory pool).

    A new result's storage costs the operating system a page fault per 4 KB on its first write;
    for an 8 MB result that is about as long as the arithmetic. Freed blocks of at least 128 KiB
    are kept, by size, and given to the next result of that size, whose pages are then already
    set up: repeated work (loops, iterative methods, sweeps) runs at a steady speed, and large
    results most of all (n = 2048 float64 `A + B` about 2.5x faster). The pool holds at most
    `limit` bytes, dropping the oldest blocks first, and no block larger than half the limit
    (one very large matrix's memory goes back to the system when it is freed); 0 turns it off
    and frees what it holds. The default is 256 MiB.

    Parameters
    ----------
    limit : int or None
        Bytes the pool may hold (>= 0); `None` restores the default.

    Returns
    -------
    int
        The previous limit.

    Raises
    ------
    TypeError
        `limit` is not an integer or None.
    ValueError
        `limit` is negative or not below 2**64.

    Examples
    --------
    import pycauset as pc

    before = pc.set_memory_pool(512 * 1024**2)  # keep up to 512 MiB
    assert pc.get_memory_pool()["limit"] == 512 * 1024**2
    pc.set_memory_pool(before)

    See Also
    --------
    get_memory_pool : the memory pool's limit and contents
    set_memory_reserve : RAM left free for the rest of the machine
    set_memory_limit : a cap on the memory PyCauset may hold
    [[guides/Storage and Memory.md|Storage and Memory]]
    """
    target = _DEFAULT_MEMORY_POOL if limit is None else _coercion.byte_count(limit, "set_memory_pool")
    before = int(native._set_memory_pool(target))
    debug(f"set_memory_pool -> {target} bytes")
    return before


def get_memory_pool() -> dict[str, int]:
    """The memory pool's limit and the bytes of freed storage it holds now.

    Returns
    -------
    dict
        `limit` (bytes, 0 when off) and `held` (bytes).

    Examples
    --------
    import pycauset as pc

    info = pc.get_memory_pool()
    assert 0 <= info["held"] <= info["limit"] or info["limit"] == 0

    See Also
    --------
    set_memory_pool : how much freed storage is kept for reuse
    get_memory_reserve : the current memory reserve
    [[guides/Storage and Memory.md|Storage and Memory]]
    """
    limit, held = native._memory_pool()
    return {"limit": int(limit), "held": int(held)}


def set_progress(enabled: bool) -> bool:
    """Show the progress bar of long calls: one line on stderr, rewritten in place.

    Any operation that runs longer than 5 seconds shows
    `pycauset eigenvalues [#########-----------]  44%  1 min 05 s spent, ~1 min 21 s left`:
    the operation's name (and its stage: `save: computing a lazy result`, `save: writing`), a
    bar, the share done (never going back within a stage), the time spent and the time left
    (`estimating time left...` until there is an estimate, `time left unknown` where there will
    be none), twice a second, erased when it ends (Storage and Memory, "Long calls"). On by
    default. Ctrl-C stops long calls either way (one LAPACK routine when it ends, with a notice at
    once; the line is not drawn after it). When the error output is not a terminal or a notebook
    (a batch job's log file), the same text is a plain line once a minute instead;
    `PYCAUSET_PROGRESS=off`, `bar` or `log` chooses at import.

    Parameters
    ----------
    enabled : bool
        True to show progress lines, False for none.

    Returns
    -------
    bool
        The previous setting.

    Raises
    ------
    TypeError
        `enabled` is not a bool.

    Examples
    --------
    import pycauset as pc

    previous = pc.set_progress(False)   # quiet
    pc.set_progress(previous)

    See Also
    --------
    set_num_threads : the thread budget
    set_io_trace : turn the IO trace on or off
    [[guides/Lazy Evaluation.md|Lazy Evaluation]]
    """
    if not isinstance(enabled, bool):
        raise TypeError(f"set_progress: expected a bool, got {type(enabled).__name__}")
    return bool(native._set_progress(enabled))


def set_bool_print(style: str | None = None, *, one: str | None = None, zero: str | None = None) -> dict:
    """How bool matrices and vectors print: 1 / 0, or a grid of block characters.

    `"digits"` (the default) prints 1 and 0 in NumPy's layout. `"blocks"` prints a grid with one
    cell per element, a filled cell for 1 and a dot for 0, like a heat map in the terminal:
    `print(c.C)` of a causal set shows the shape of its order at a glance. Each cell is two
    characters wide by default, so cells come out about square in a terminal. Large objects are
    summarised as usual (`np.set_printoptions`: the edge rows and columns, an ellipsis cell for
    the hidden middle). The setting applies to `print` / `str` and `repr` of every bool object
    (a causal set prints its matrix with it) until it is changed again. The block characters
    need a terminal that shows Unicode (VS Code's, Windows Terminal, any Linux terminal).

    Parameters
    ----------
    style : str or None
        `"digits"` or `"blocks"`. None: `"blocks"` when `one` or `zero` is given, else
        `"digits"` (so `pc.set_bool_print()` restores the default).
    one : str or None
        With `"blocks"`: the cell for a 1 (default `"██"`); any string, padded to the wider of
        the two cells. Ignored with `"digits"`.
    zero : str or None
        With `"blocks"`: the cell for a 0 (default `"· "`).

    Returns
    -------
    dict
        The previous setting (`style`, `one`, `zero`): `pc.set_bool_print(**previous)` restores
        it.

    Raises
    ------
    ValueError
        `style` is neither `"digits"` nor `"blocks"`, or the cells cannot be written to this
        console (a Windows console in the cp1252 code page cannot show `"██"`: pass
        `one="#", zero="."`, or set `PYTHONIOENCODING=utf-8`).
    TypeError
        `one` or `zero` is not a string.

    Examples
    --------
    import pycauset as pc

    previous = pc.set_bool_print("blocks")
    print(pc.spacetime.MinkowskiDiamond(2).sprinkle(12, seed=1).C)        # a grid of blocks and dots
    pc.set_bool_print("blocks", one="#", zero=".")
    pc.set_bool_print(**previous)          # back to 1 / 0

    See Also
    --------
    get_bool_print : the current bool print setting
    causal_matrix : a bit-packed strictly upper triangular matrix
    """
    from .. import formatting as _fmt

    if style is None:
        style = "blocks" if (one is not None or zero is not None) else "digits"
    if style not in ("digits", "blocks"):
        raise ValueError(f"set_bool_print: style must be 'digits' or 'blocks', got {style!r}")
    for name, value in (("one", one), ("zero", zero)):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"set_bool_print: {name} must be a string, got {type(value).__name__}")
    default_one, default_zero = _fmt.BOOL_BLOCKS
    one = default_one if one is None else one
    zero = default_zero if zero is None else zero
    if style == "blocks":
        # A console that cannot show the cells raised UnicodeEncodeError at the first print.
        import sys

        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        try:
            (one + zero + "".join(_fmt.summary_marks(one, zero))).encode(enc)
        except (UnicodeEncodeError, LookupError):
            raise ValueError(f"set_bool_print: this console ({enc}) cannot show the cells "
                             f"{ascii(one)} / {ascii(zero)}: "
                             f"pass one='#', zero='.', or run with PYTHONIOENCODING=utf-8") from None
    previous = _fmt.bool_print()
    _fmt.set_bool_print(style, one, zero)
    return previous


def get_bool_print() -> dict:
    """The current print setting of bool objects (`set_bool_print`).

    Returns
    -------
    dict
        `{"style": "digits" or "blocks", "one": ..., "zero": ...}`.

    Examples
    --------
    import pycauset as pc

    assert pc.get_bool_print()["style"] in ("digits", "blocks")

    See Also
    --------
    set_bool_print : how bool matrices print
    """
    from .. import formatting as _fmt

    return _fmt.bool_print()

def set_memory_reserve(limit: int | None) -> int:
    """Set the memory reserve: RAM that PyCauset leaves free for the rest of the machine.

    New objects go to files when RAM minus the reserve cannot hold them. The reserve is the
    floor of PyCauset's headroom, not all of it: PyCauset also follows the operating system's
    own measure of memory pressure (Linux PSI, Windows' low-memory notification), keeps the
    data it has not yet written to disk at about two seconds of the disk's writing, gives back
    the memory it holds when memory gets short, and pauses its kernels while memory is short
    and PyCauset is what grows (Ctrl-C ends a pause). The machine slows to the disk's speed
    instead of freezing. Results never depend on it.

    Parameters
    ----------
    limit : int or None
        The reserve in bytes; 0 uses everything; `None` restores the default (10% of the RAM
        the process may use, a container's limit included; at most 2 GiB).

    Returns
    -------
    int
        The reserve now in effect.

    Raises
    ------
    TypeError
        `limit` is not an integer or None.
    ValueError
        `limit` is negative or not below 2**64.

    Examples
    --------
    import pycauset as pc

    pc.set_memory_reserve(4 * 1024**3)   # keep 4 GiB free
    assert pc.get_memory_reserve() == 4 * 1024**3
    pc.set_memory_reserve(None)

    See Also
    --------
    get_memory_reserve : the current memory reserve
    set_memory_limit : a cap on the memory PyCauset may hold
    set_memory_pool : how much freed storage is kept for reuse
    [[guides/Storage and Memory.md|Storage and Memory]]
    """
    target = _DEFAULT_MEMORY_RESERVE if limit is None else _coercion.byte_count(limit, "set_memory_reserve")
    native._set_ram_safety_margin(target)
    debug(f"set_memory_reserve -> {target} bytes")
    return int(native._get_ram_safety_margin())


def get_memory_reserve() -> int:
    """The memory reserve: bytes of RAM PyCauset leaves free for the rest of the machine.

    Returns
    -------
    int
        The reserve in bytes (10% of the RAM the process may use, a container's limit
        included; at most 2 GiB; unless set).

    Examples
    --------
    import pycauset as pc

    assert pc.get_memory_reserve() > 0

    See Also
    --------
    set_memory_reserve : RAM left free for the rest of the machine
    get_memory_limit : the current memory limit
    [[guides/Storage and Memory.md|Storage and Memory]]
    """
    return int(native._get_ram_safety_margin())


def set_memory_limit(limit: int | None) -> int | None:
    """Cap the memory PyCauset may hold, for sharing a machine with other work.

    New objects live in RAM while they fit in the memory budget: the free memory less the
    reserve (`set_memory_reserve`), less the working memory of running calls. A limit caps that
    budget further: at most `limit` bytes less what PyCauset's process already holds (its private
    memory; mapped file pages, which the OS reclaims, are not counted). Past it new objects go to
    memory-mapped files and kernels take smaller working buffers. Objects already created stay
    where they are. Objects below 1 MiB stay in RAM whatever the limit.

    Parameters
    ----------
    limit : int or None
        The cap in bytes; `None` restores the one in effect at import (none, or
        `PYCAUSET_MEMORY_LIMIT`).

    Returns
    -------
    int or None
        The limit now in effect (None: none).

    Raises
    ------
    TypeError
        `limit` is not an integer or None.
    ValueError
        `limit` is negative or not below 2**64.

    Examples
    --------
    import pycauset as pc

    pc.set_memory_limit(8 * 1024**3)  # hold at most 8 GiB; larger results go to files
    m = pc.zeros((5000, 5000))
    pc.set_memory_limit(None)

    See Also
    --------
    get_memory_limit : the current memory limit
    set_memory_reserve : RAM left free for the rest of the machine
    set_backing_dir : where the files go
    set_memory_pool : how much freed storage is kept for reuse
    [[guides/Storage and Memory.md|Storage and Memory]]
    """
    target = _DEFAULT_MEMORY_LIMIT if limit is None else _coercion.byte_count(limit, "set_memory_limit")
    if limit is not None and target == 0:
        raise ValueError("set_memory_limit(0): a limit of 0 bytes; use None for no limit")
    native._set_memory_limit(target)
    debug(f"set_memory_limit -> {target or None} bytes")
    return get_memory_limit()


def set_io_trace(enabled: bool) -> bool:
    """Turn the IO trace (`last_io_trace`) on or off; it is off by default.

    When on, each traced call records its operands and the kernels the engine ran, which costs
    about 2 microseconds per call: about half of a small call (a 4 x 4 `trace` or `matmul`), nothing
    measurable on large ones. Off (the default) the calls run without it. The environment variable
    `PYCAUSET_IO_TRACE=1` turns it on at import.

    Parameters
    ----------
    enabled : bool
        True to record traces, False to stop.

    Returns
    -------
    bool
        Whether it was on before the call.

    Examples
    --------
    import pycauset as pc

    before = pc.set_io_trace(True)
    pc.trace(pc.matrix([ [1.0, 2.0], [3.0, 4.0] ]))
    assert pc.last_io_trace("trace")["op"] == "trace"
    pc.set_io_trace(before)

    See Also
    --------
    last_io_trace : the record of a traced call
    clear_io_traces : forget the recorded traces
    [[guides/Performance Guide.md|Performance Guide]]
    """
    if not isinstance(enabled, bool):  # as set_progress (any object was taken as its truth value)
        raise TypeError(f"set_io_trace: expected a bool, got {type(enabled).__name__}")
    was = _context.io_observer is not None
    _context.io_observer = IO_OBS if enabled else None
    return was


def last_io_trace(op: str | None = None) -> dict[str, Any] | None:
    """The record of the most recent traced call, or of the most recent call of one operation.

    Records are kept only while the trace is on (`set_io_trace(True)`; off by default). Traced
    calls are the `pycauset.<op>(...)` functions (`matmul`, `inv`, `solve`, the
    decompositions and norms, `trace`, `determinant`, the bitwise functions, ...); operators such
    as `a @ b` are not traced, and neither are reductions (`sum`, `max`, ...), element-wise
    functions, `kron`, `expm`, `save` and `load`. A traced call that calls another one records
    only the outer call.

    Parameters
    ----------
    op : str or None
        An operation name (`"matmul"`); `None` for the most recent call of any operation.

    Returns
    -------
    dict or None
        A copy of the record, or `None` when there is none.

    Notes
    -----
    A record holds facts only:

    | Key | Meaning |
    |---|---|
    | `op` | the operation name |
    | `operands` | one dict per input: `shape`, `dtype`, `storage`, `backing_file` |
    | `kernels` | every kernel the engine ran for the call, in order (`"cpu.matmul.f64"`, ...) |
    | `plan` | the call's memory plan (`route`, `claim` bytes, `result_bytes`, `passes`), or `None` |
    | `timestamp` | `time.time()` at the start of the call |

    `storage` is `"memory"`, `"file"`, `"temp"` (an automatically named file) or `"pending"` (a
    lazy product not computed yet).

    Examples
    --------
    import pycauset as pc

    A = pc.matrix([ [1.0, 2.0], [3.0, 4.0] ])
    before = pc.set_io_trace(True)
    pc.matmul(A, A)
    t = pc.last_io_trace("matmul")
    assert t["op"] == "matmul" and t["operands"][0]["storage"] == "memory"
    pc.set_io_trace(before)

    See Also
    --------
    set_io_trace : turn the IO trace on or off
    clear_io_traces : forget the recorded traces
    [[guides/Performance Guide.md|Performance Guide]]
    """
    if op is not None and not isinstance(op, str):  # 2.5 or object() returned None, as "no record"
        raise TypeError(f"last_io_trace: op must be a str or None, got {type(op).__name__}")
    return IO_OBS.last(op)


def set_order_route(route: str) -> str:
    """Force the route causal sets of stored points take, or give the choice back to the planner.

    A set of stored points (`spacetime.sprinkle`) answers order questions from its points, and
    the planner builds the causal matrix's bits where they pay (the iterative eigensolvers in 3D
    and 4D, readers with no route over points). This switch overrides that, for tests and
    benchmarks. It is process-wide, and returns the previous route, to restore it.

    Parameters
    ----------
    route : str
        `"auto"` (default): the planner decides. `"points"`: never build the bits by choice (a
        reader with no route over points, such as `np.asarray(c.C)` or a dense eigensolver,
        still builds them). `"points-rows"`: as `"points"`, without the 2D dominance chart (rows
        made from the points). `"bits"`: build the bits (no notice) the first time an order
        operation reads the set, and read them.

    Returns
    -------
    str
        The previous route.

    Notes
    -----
    The decisions of a traced call (the `pycauset.<op>` functions such as `pc.matmul` and
    `pc.eigvalsh`, not operators or `CausalSet` methods) are in the IO trace
    (`set_io_trace(True)`): `last_io_trace()["kernels"]` lists
    `"order.route: points, dominance chart"`, `"order.route: points, rows"` or a forced
    route where a call read a set's points, `"order.plan: ..."` where the planner chose to
    build the bits, and `"order.build: bits, planned"` or `"order.build: bits, on read"` where
    they were built (on the calling thread; a build on a worker thread is not listed).

    Every route gives the same values, bit for bit; only the time and memory differ.

    Examples
    --------
    import pycauset as pc

    c = pc.spacetime.MinkowskiDiamond(2).sprinkle(2000, seed=1)
    before = pc.set_order_route("points-rows")
    s = pc.sum(c.C)
    pc.set_order_route(before)
    assert s == pc.sum(c.C)

    See Also
    --------
    set_io_trace : record the route each call took
    [[docs/classes/spacetime/pycauset.CausalSet.md|CausalSet]] : sets of stored points and their routes
    """
    if not isinstance(route, str):
        raise TypeError(f"set_order_route: expected a str, got {type(route).__name__}")
    return native._set_order_route(route)


def clear_io_traces() -> None:
    """Forget the recorded IO traces (a diagnostic helper; nothing depends on them).

    Examples
    --------
    import pycauset as pc

    pc.clear_io_traces()
    assert pc.last_io_trace() is None

    See Also
    --------
    set_io_trace : turn the IO trace on or off
    last_io_trace : the record of a traced call
    """
    IO_OBS.clear()
