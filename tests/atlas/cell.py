"""Atlas cells timed as the timing pass times them, with the kernels they ran.

    python -m tests.atlas.cell op structures dtypes views      (comma-separated lists)

e.g. `python -m tests.atlas.cell matvec symmetric,antisymmetric float32 plain,T`: per cell,
PyCauset's and NumPy's best times (ms), the speed (NumPy time / PyCauset time) and the first
eight distinct kernel-trace entries of one call. For looking into a cell of TIMING.md; the
table itself comes from `python -m tests.atlas.timing`.
"""
from __future__ import annotations

import sys
import warnings

import pycauset as pc  # before NumPy, as the timing pass imports them

import numpy as np

from tests.atlas import atlas as A
from tests.atlas import timing as T  # also switches the derived-value cache off


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 4:
        print(__doc__)
        return 2
    name = argv[0]
    op = A.OP_BY_NAME[name]
    for structure in argv[1].split(","):
        for dtype in argv[2].split(","):
            for view in argv[3].split(","):
                key = f"{name}/{dtype}/{structure}/{view}"
                lazy_before = pc._native._get_lazy() if hasattr(pc._native, "_get_lazy") else True
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        _, x, y, a, b = T.cell_inputs(name, structure, dtype, view)
                        pc._native._set_lazy(False)
                        pc._native._debug_kernel_log_start()
                        try:
                            op.run(x, y)
                        finally:
                            log = pc._native._debug_kernel_log_stop()

                        def run_np(a=a, b=b):
                            with np.errstate(all="ignore"):
                                op.ref(a, b)

                        T.keep_ranges(name)  # as the timing run: value ranges remembered
                        t_np, t_pc = T._paired(run_np, lambda x=x, y=y: op.run(x, y))
                except Exception as e:  # noqa: BLE001 - reported, never silent
                    print(f"{key}: {type(e).__name__}: {str(e)[:100]}")
                    continue
                finally:
                    pc._native._set_lazy(lazy_before)
                kinds = list(dict.fromkeys(log))[:8]
                print(f"{key}: pc {t_pc * 1e3:8.3f} np {t_np * 1e3:8.3f} speed {t_np / t_pc:5.2f}  {kinds}",
                      flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
