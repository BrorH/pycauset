# Handoff: the repo-health code review (written 2026-12-11, for the next session)

You are a local session on the maintainer's Windows PC, running with **Ultracode**: you may run
multi-agent workflows (reviewers, then independent verifiers of each finding). The maintainer
points you at this file. Read it whole, then `CLAUDE.md`, `review/NEXT.md`, `review/R1.md` (§8's
decisions win over everything else).

## 0. Where the project is
PyCauset is "NumPy for causal sets": a C++20 engine behind a NumPy-like Python API. R1's work
queue is done (last commit 1dd9fc24; VERIFY.md rows up to 467). The maintainer's plan: **this
review**, then a documentation update (a separate Ultracode job: **not yours**), then R1 is
called complete and R2 begins. The R1 deadline is 2026-12-24.

## 1. Your job, in the maintainer's terms
A review of the **meta health** of the repo. It brings users nothing new; it makes the code
easier to maintain going into R2. Understand every piece of code and check that it does what it
is supposed to do. In particular:

1. **Placement.** Are files where they should be (by layer: `include/` / `src/` / `python/` /
   `tests/` / `tools/` / `benchmarks/` / `review/`)? Does the architecture map
   (`documentation/internals/Architecture.md`) match the tree?
2. **Size.** Files too big (`tests/engine/test_regressions.py` is 15,600 lines;
   `src/math/LinearAlgebra.cpp` 4,100; `python/pycauset/_internal/api/compute.py` 2,400) or too
   small (a file that is one function, a header for one constant). Propose splits and merges
   with the reason; a split must not raise any translation unit's compile memory past ~2.5 GB.
3. **Use.** Is every function, class, file, binding, test helper, tool and script used? **Dead
   and outdated code is to be removed**: pre-alpha, no backwards compatibility, a removed thing
   goes with its docs (`documentation/project/protocols/Pre-alpha Policy.md`).
4. **Comments.** Are they accurate? Comments that describe old behaviour, name the wrong
   function, give stale measurements or mention sessions or rounds (not allowed in code) are
   findings.
5. **The long-untouched files.** For each, its role, and whether it still has one. The oldest
   by last commit: `include/pycauset/core/MemoryHints.hpp`, `tests/test_cow.cpp` (2025-12-08),
   `python/pycauset/_internal/__init__.py`, `include/pycauset/core/Nvtx.hpp`,
   `include/pycauset/core/IOAccelerator.hpp`, `tests/test_io_accelerator.cpp`,
   `include/pycauset/core/MatrixTraits.hpp`, `include/pycauset/math/Eigen.hpp`. Get the full
   list from git (`git log --format=@%cs --name-only`), not from file times.
6. **Loose files.** 46 untracked scripts in `benchmarks/` and two stray data files `_vals`,
   `_vecs` (2026-08-30) in the root: **the maintainer's, not yours to delete**. List what each
   is and propose keep / move / delete; delete only what they approve.
7. **Does it do what it says?** Each area's code against its contract (docstrings, the docs'
   promises, the protocols in `documentation/project/protocols/`). A wrong result or crash in a
   core cell is fixed at once, with a regression test, as always.

Earlier passes to build on, not repeat: `review/DEADCODE.md` and `review/deadcode/` (the
dead-code program and its definition: code is dead if removing it changes nothing a user can
observe), `review/INVENTORY.md`, `review/RESTRUCTURE.md`, `review/areas/`. Check what they
claim is still true.

**Not your job:** the documentation overhaul (only fix a doc your change makes false), new
features, dtype x structure x view polishing (R1.md §8, 2026-12-11).

## 2. Your second job: a better way to track work and hand over
Today the project is run from markdown: `review/R1.md` / `R2.md` (plan and queue), `NEXT.md`
(handoff, rewritten each session), `VERIFY.md` (467 finding rows), `LOG.md` (5,100+ lines of
history), `TESTERS.md`, `features/`, test notes, `CLAUDE.md` and the auto-memory
(`~/.claude/projects/...pycauset/memory/`). The maintainer's words, in short:

- They want a **project manager's view**: mark things done, move things in and out of focus,
  ideally with a GUI, and see the repo's health and where work is happening. The Claude desktop
  app is too hands-off for this, and VS Code too hands-on.
- It must be **natively connected to the agentic coding sessions**: agents create and update
  items and read the state, not only the maintainer.
- **Do not build one.** Someone has solved this. A small one-time payment or about **$5 a month
  for a few months** is fine; it need not be an industry standard (this is not Shopify).
- **Handover:** a better way than writing "always do X, Y, Z" into CLAUDE.md, which does not
  work for everything.

Deliver a short recommendation: two or three candidates at most, each with its current price
(check it; do not quote from memory), how an agent drives it (an MCP server, a CLI, an API),
what the maintainer would see and do in its GUI, and a migration plan (which markdown files
become what; what stays as files). The repo is already on GitHub (`gh` works here, CI runs
there), so **GitHub Issues + Projects is the baseline to beat**: say plainly if nothing beats it.
For the handover, consider mechanisms that do not depend on an agent reading and obeying prose:
state that lives in the tracker, Claude Code hooks (a session-start hook that loads the current
state; checks before a commit), skills for repeated procedures, CI checks for rules that can be
checked. Recommend; the maintainer decides and pays. Set nothing up before they do.

## 3. Ask the maintainer first (their calls, not yours)
1. R1.md §2: from 12-18 only wrong results and crashes are fixed, and code changes end 12-21.
   Removals and restructures are code changes. May they land on `main` past those dates, or
   do larger ones wait for R2 (on a branch)?
2. Does this review replace the two clean testing rounds of R1.md §5 (open in NEXT.md §5)?

## 4. How to run it (Ultracode)
- **Phase 1, inventory** (one agent or a script): every tracked file with its size, last
  commit, role in one line, and who uses it (includes, imports, bindings, CMake targets,
  pytest collection, CI workflows). For Python dead code `vulture` is a fast first pass; for
  C++, unreferenced symbols (`-Wunused`, a linker map, or grep over the bindings). Its
  suspicions are leads, not findings.
- **Phase 2, review by area** (one reviewer per area, in parallel): the core (`core/`,
  storage, memory, LongRun), matrix / vector classes, the math layer (`src/math`), the CPU
  kernels (`src/compute/cpu`), the bindings, the Python package, the tests, tools / CI /
  benchmarks / build. Each reads its code whole, not in excerpts.
- **Phase 3, verify every finding independently** before acting: a second agent that gets the
  claim and the code, not the reviewer's reasoning, and tries to refute it. "Dead" means
  nothing reaches it: check the bindings, the stub, the docs' examples, the tests and CI.
- **Phase 4, fix** in small commits, one area at a time, gates before each (NEXT.md §7). Two
  writers never touch the same files; **one build at a time** (they share `build/win_msvc` and
  copy the module into `python/pycauset`); never build while gates run. Every removal: its
  docs, stub (`tools/gen_stub.py`), API pages (`tools/gen_api_docs.py`) and records go too.
- **Deliverables:** `review/CODE_REVIEW.md` (findings by area: what, evidence, action taken or
  proposed), the commits, the tool and handover recommendation (§2), and NEXT.md rewritten.

## 5. Rules that bind every agent you start (copy them into each brief)
- **The machine is the maintainer's everyday PC.** No run may make it unusable; never write
  more than about 10 GB of files at once. Heavy runs go under the session's watchdog (RAM,
  disk and time caps). A sprinkle of 10^6 elements reserves a 62 GB file at once: do not.
- **Never open a plot or browser window.** Every Python run sets `PLOTLY_RENDERER=json` and
  `MPLBACKEND=Agg` and never calls `.show()` / `pc.show`; figures go to files.
- Windows rules in `CLAUDE.md` (no `__int128`, no identifiers `small` / `near` / `far`, the MSVC
  lambda rule, `PoolScratch` for scratch buffers); after a kernel-header change, also compile
  with VS 18 (CI's Windows compiler).
- No silent fallbacks, one code path per operation, NumPy is the oracle and never a backend.
- Push gate-passing work to `main` without asking (`git fetch`, fast-forward only); look at CI
  after each push. No PyPI uploads.
- Tell the maintainer roughly when each running step will be done; end each turn with what is
  done, what is next and how the plan stands, in plain words.
