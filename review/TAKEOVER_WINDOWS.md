# Takeover note: session 13 on the maintainer's Windows machine

From the session-12 Linux agent (handed over Dec 3, ~10:15 UTC). It's short on purpose: the full
handoff is `review/NEXT.md`, and this note only gets you there quickly.

## Where things stand
- `main` is at 1f26e82 or later. Every change is gated and pushed; nothing is waiting anywhere else.
- CI on b1d102a: Linux, macOS and **Windows (MSVC) all green**.
- CI on the latest `main` commit was still running at handoff (pushes cancel older runs).
  **Check it first.** The ASan job should now pass:
  1f26e82 set `quarantine_size_mb=128`. Before that, the default 256 MB quarantine kept a freed
  200 MB matrix resident and failed `test_repeated_large_allocations_do_not_accumulate`
  (LOG.md has the evidence). If it still fails, that's your first item.
- Last full Linux timing (TIMING.md): 3,169 of 14,321 cells below 0.9x NumPy, median 1.79x.
  On causal-set cells (198): 57 below 0.9x, median 1.18x.

## Read, in this order
1. `CLAUDE.md`: build, test, and the Windows rules.
2. `review/NEXT.md`: §0 is **your task list**, §5 the working rules, §6 the state and open leads.
3. `review/WINDOWS_RUN.md`: what the session-11 Windows run found and fixed.
4. The session-12 tail of `review/LOG.md`, for the numbers behind recent changes.

## Setup
- Run `vcvars64.bat` (or use an "x64 Native Tools" prompt), then:
  - `cmake -S . -B build/win_msvc -G Ninja -DCMAKE_BUILD_TYPE=Release`
  - `cmake --build build/win_msvc`
  - Copy `_pycauset.pyd` and `pycauset_core.dll` into `python\pycauset\`.
- The checkout holds ~8 GB of stale, git-ignored build folders (NEXT §0 names them). They are safe
  to delete; only `build\win_msvc` is used.

## Gates (before every commit)
Run these from CLAUDE.md:
- the pytest commands: engine + blockmatrix, then the same with `PYCAUSET_LAZY=0`, then atlas
- ruff
- `tools/gen_stub.py --check`

Every item gets a regression test in `tests/engine/test_regressions.py`. Commit and push to
`main` (no PRs), and keep `review/LOG.md` and `review/NEXT.md` current as you go.

## The work: NEXT §0, in order
1. **SIMD on MSVC.** Every `target("avx2" / "f16c" / "popcnt")` fast path is compiled out under
   MSVC, so Windows runs the baseline copies. Move them into their own `/arch:AVX2` units with
   runtime dispatch. Measure before and after.
2. **Full atlas timing on this machine** (~50 min) and `benchmarks/parity.py`.
   - Write the Windows results to their own file: TIMING.md is the Linux record.
3. **PLAN 6.4** (out-of-core benchmark on a real disk) and **5.4** (re-measure the README claims).
4. **The ONE_OPENBLAS.md Windows to-do**, if still open.
5. **MSVC compile memory per unit** (the rule is at most ~2.5 GB per unit).

## Things that bit session 12
- **GCC is lenient where MSVC is not.** Inside a generic lambda, a type the enclosing template fixes
  (`R::value_type` with R = int8) is checked even in a discarded `if constexpr`. This broke the
  Windows/macOS wheels for an hour (68a58f9). Put such code in a function template (CLAUDE.md).
- **Timing:** import pycauset before NumPy, don't time while a build or test run is going, and use
  `pc._native._set_derived_cache(False)` so you time computations, not cached answers.
- **Windows rules:**
  - `pycauset::int128`, never `__int128`.
  - No identifiers `small` / `near` / `far`.
  - DLL data needs `PYCAUSET_CORE_DATA`.
  - No process-wide state in inline header functions.

## Open, not Windows-specific
- **NEXT §6 lead 9:** dense element-wise ops with mixed operand dtypes (int8 + int16, and
  value-bounds widening) run 5-10x NumPy's time. Found at the end of session 12, not fixed.
- **Maintainer decision pending:** integer division option A vs B. A (int / Python int gives
  float64) is implemented. Don't change it unless the maintainer answers.
