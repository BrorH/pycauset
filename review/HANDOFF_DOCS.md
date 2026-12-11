# Handoff: the documentation, written for the reader (2026-12-11, for the cloud session)

You take over the PyCauset documentation from a local session on the maintainer's PC. Read this
whole page before you change anything, then `CLAUDE.md`, `review/NEXT.md`, and
`documentation/project/protocols/Documentation Protocol.md` section 4 (the rules).

**The job, in the maintainer's words:** spend a lot of time on it; we do not need more pages,
the amount is fine; keep iterating on quality. Make sure everything is correct, every
user-facing function is documented with examples and See also links, the guides tell a story,
and nothing reads as written by an AI agent.

## 1. Where things stand

- R1's code and its definition of done are complete (R1.md section 5, all ticked; the release
  lines are what is left). The docs are the last piece before the maintainer's check and the
  release.
- Two rewrite passes ran on 2026-12-11. The first (by area, with fact checkers) got the facts
  right and the reader wrong. The maintainer rejected it page after page (section 2). The
  second pass (`review/docs/rewrite_workflow.js`, brief `review/docs/WRITER_BRIEF.md`:
  rewrite, newcomer critique, fix) was running when the session ended; see the commit after
  this file for which groups finished.
- **The second pass finished** (all ten groups: rewrite, newcomer critique with 36-53 quoted
  issues per group, fix). Its result is committed with this file: every example runs, the
  strict build passes. It is better, not done: `python tools/check_docs_style.py` still reports
  71 hits in `guides/` and 17 in `guides/howto/` (mostly print-and-comment examples the fixers
  left, unlinked names, a few `@` and class-name prints), and about 400 on pages no pass covered:
  the API reference (`docs/functions/` from docstrings, `docs/classes/`, `docs/index.md`) and the
  developer pages. One fixer created `guides/Structured Operation Tables.md` (the Matrix
  Guide's result tables, moved off it) against "no new pages": decide whether it stays or the
  tables fold back in shorter form.
- Rewritten by hand to the standard, and the reference for voice and examples:
  `documentation/index.md`, `README.md`, `documentation/guides/Installation.md`,
  `documentation/guides/Quickstart.md`.
- Rendering fixed and checkable (commit fb710cc2): math, Mermaid, the code font, `[[` in code.

## 2. What the maintainer said, all of it

They were "hugely disappointed": three pages in, glaring issues, "AI slop", "embarrassing". The
common root, which the maintainer named and asked to be eliminated, not patched: **the pages were
written from the writer's context, not the reader's** (Grice's maxims). Each complaint, and what
it is an instance of:

1. **Rhetoric.** The home page's "What PyCauset is" ("Its physics is linear algebra on the
   causal matrix", "built so those matrices do fit") read as "the most AI written stuff ever".
   Write plain statements of what the library is and does.
2. **False claims about what matters.** "The sets worth studying have hundreds of thousands to
   millions of elements" is untrue: small (and larger) sets are interesting. Never say which
   physics is worth doing.
3. **Examples that show internals.** The first example printed `type(C).__name__` and the
   Myrheim-Meyer dimension: "who the hell wants to print type(C).__name__ as their first
   calculation?" A reader on page one does not know what "TriangularMatrix bool" means. Show a
   task and the answer the user wants.
4. **Recency bias (relevance).** "Stops on Ctrl-C" on the front page: true, but a hyper-specific
   reference to what the developers had just been working on. Same: "The plots use plotly,
   which pip install pycauset installs too" (Installation), the import-order caveat in the
   Quickstart's second paragraph.
5. **Proving instead of telling (quantity).** The front page tried so hard to prove itself that
   there was "no room to breathe, no story". "What is in this release" on the front page:
   release notes belong in CHANGELOG.md, not the FRONT PAGE.
6. **The wrong form (manner).** Dependencies mentioned in passing instead of listed (list what
   is installed and what is bundled: NumPy, Plotly; OpenBLAS in the wheel). Results as
   `print(x)  # value` instead of an interactive Python session. `@` everywhere: "I never use @,
   I use .dot(), and a lot of other people do too; don't make people think it's a special
   operation."
7. **Claims that rot (durability).** "macOS: not supported in this release": what does "this
   release" mean in four months? State it per version or as a plain fact.
8. **Complicated setups.** Snippets that open with `rng = np.random.default_rng(0);
   A = pc.asarray(rng.standard_normal((1000, 1000)))`: don't introduce new concepts and
   functions in the setup of an example. Use the simplest data: a small literal, `pc.ones`,
   a sprinkled set.
9. **Unlinked names.** Every function named in prose (e.g. `pc.set_export_max_bytes(n)` in
   Storage and Memory) links to its API page, not just code formatting.
10. **Internal notes on the public site.** "Experimental in Release 1 (maintainer, 2026-12-05):
    ... review/VERIFY.md (entry 52)" in Block Matrices: "I don't want to be referenced as
    maintainer." (That page is under internals, which the maintainer accepted as developer
    docs, so pointers to design files may stay there; names, dates of decisions and record
    numbers may not. Guides: none of it, and no R1 / R2 codenames.)
11. **Math must render, always.** `C_{ij} = 1 \text{ if } ...` showed as "C_ij = 1 1i ≺ j ...
    0ois" (letters inside `\text{}` missing). Every formula must be checked as rendered.
12. **Mermaid must render, always.** "Many a time the text isn't aligned or is outside its
    bounding box."
13. **Monospace grids must line up.** The bool "blocks" display in Visualization ("In the
    terminal") was ragged: the dots and the blocks had different widths.
14. **Show what you describe.** Visualization, "Figures for a paper": there is no figure. A
    section about a figure shows the figure.
15. **Judges.** After writing, spawn judges who are newcomers to both causal sets and PyCauset,
    reading for the first time; they grade each page section by section, and the poorest
    sections are rewritten (section 5).

Fixed already: 1, 2 (home, README, User Guide, Causal Sets), 3-8 on the four hand-written
pages, 10 (developer pages), 11-13 (rendering, verified in a browser on sample pages). Not
yet: 14, the judges, and 3-9 on the pages the second pass did not finish or did badly.

## 3. Mistakes of the previous session (learn from them)

- **The brief caused the slop.** It told writers to "show the output a reader would want to
  see: shapes, dtypes, class names". Writers did exactly that. A brief's examples are copied.
- **Checkers checked facts, not value.** Every printed value was right; nobody asked whether it
  was worth printing, or what a newcomer makes of it. Correct and useless passed.
- **The session did not read its own output** before reporting it done. It spot-read one page.
- **Scope blind spots.** Internals and project pages were in neither pass, and carried our
  working notes onto the public site.
- **Rendering was assumed, not looked at.** MathJax's fonts, two competing Mermaid loaders, a
  web font without block characters: all invisible in the Markdown, all obvious in a browser.
- **Writers carry their week into the page**: whatever was fixed or discussed recently (Ctrl-C,
  plotly, import order) shows up as if it mattered to a first-time reader.

## 4. The rules (the source is Documentation Protocol section 4)

- Relevance, quantity, manner, public-not-private, durability, as listed there.
- Sessions: ```pycon blocks, `>>>` lines followed by exactly what Python prints. The doc test
  runs them as doctests in the page's namespace (`...` matches anything in an output line).
- `A.dot(B)` for products; say once per page that `A @ B` is the same.
- Simplest setup; a function a reader has not met is introduced in prose first, with a link.
- Link every PyCauset name in prose to its page: from `documentation/guides/`
  `[`pc.solve`](../docs/functions/pycauset.solve.md)`, from `guides/howto/` `../../docs/...`;
  once per section. Check the target exists.
- No em or en dashes, no emojis, no marketing words, no "this release" / "now" / "currently".
- No new pages.

## 5. The work, in order

1. **Land the second pass.** Look at `git log -3` and `git status`: the pass's result is either
   committed (with which groups finished) or not. Run the checks of section 6 on every guide.
2. **Read every guide yourself**, top to bottom, as a newcomer, before and after agents touch
   it. Fix by hand what is quick. Compare with the four hand-written pages.
3. **Judges** (`review/docs/judge_workflow.js`; `args: {batches: [[page, ...], ...],
   threshold: 7}`): a persona who knows Python and NumPy but not causal sets or PyCauset reads
   each page and grades every section 1-10 with quotes; sections below the threshold are
   rewritten from the comments; fresh judges grade them again. Loop until no section is below 7
   and the median is 8 or more. Include README.md and `documentation/index.md`. Judges and
   writers must be different agents; give writers the judges' quotes, not a summary.
4. **Rendering, every page with math or diagrams** (section 6): 11 pages have math (177
   formulas), 8 have Mermaid diagrams. Look at screenshots, not only the script.
5. **Specific open items:** Visualization "Figures for a paper" needs the figure (a script in
   `tools/figures/`, matplotlib, `MPLBACKEND=Agg`); the API reference function pages are
   generated from docstrings (`tools/gen_api_docs.py`): their Examples sections follow the same
   rules (edit the docstrings, regenerate, `--check` passes); `python tools/check_docs_style.py`
   must end clean for README and every page under `documentation/`.
6. Commit per group of pages, gates first (section 6); push to `main` (fast-forward; see
   NEXT.md section 6); look at CI after each push.

## 5a. How to run the writers, critics and judges

Two ways, same steps. A Workflow script needs Ultracode on, or the maintainer's prompt saying
"use a workflow"; single subagents (the Agent tool) need neither.

**With a workflow** (preferred: deterministic, parallel, resumable):
- `review/docs/rewrite_workflow.js`: per group of pages, a writer (main model) rewrites against
  `review/docs/WRITER_BRIEF.md`, then a newcomer critic (a cheaper model is fine) lists every
  violation with exact quotes and does not edit, then a fixer applies the critique and runs the
  doc test. Edit its GROUPS to the pages you want; launch with `Workflow({scriptPath:
  "review/docs/rewrite_workflow.js"})` (copy it to your scratchpad first if the path must be
  absolute; the brief path inside is relative to the repo root).
- `review/docs/judge_workflow.js`: `Workflow({scriptPath: ..., args: {batches: [["README.md",
  "documentation/index.md", "documentation/guides/Quickstart.md"], [...]], threshold: 7}})`.
  Batches of 3-4 pages; each judge grades every section 1-10 with quotes; sections below the
  threshold go to a rewrite agent with the quotes; fresh judges grade the rewritten pages. The
  script returns both rounds' grades: read them, and run it again on what is still below 7.
- Writers and judges are always different agents; a judge never edits; a writer gets the
  judges' exact quotes. Two writers never edit the same file at once.

**Without a workflow:** the same loop by hand with the Agent tool, one group at a time: spawn
a judge (give it the persona and the grading instructions from `judge_workflow.js`, ask for
the structured grades), read its grades, spawn a writer for the low sections with the quotes,
then spawn a fresh judge for the rewritten page.

**Your own part, either way:** read every page yourself after each round. The agents check
each other; only you can see whether the whole reads as one story in one voice.

## 6. Checks and mechanics

- Build the engine first (Linux): `pip install scipy-openblas64==0.3.34.481.3`, then
  `cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release` and `tools/build.sh` (CLAUDE.md).
- Examples: `PYTHONPATH=python PLOTLY_RENDERER=json MPLBACKEND=Agg python -m pytest -q -p no:cacheprovider tests/engine/test_doc_snippets.py`
  (every guide, the how-to folder, the home page, README, the API pages).
- Style: `python tools/check_docs_style.py` (mechanical rules; exit 1 when anything is found).
- Site: `NO_MKDOCS_2_WARNING=1 mkdocs build --strict -d build/site` (never `-q`).
- API pages: `PYTHONPATH=python python tools/gen_api_docs.py --check`; the stub
  `tools/gen_stub.py --check` after a docstring change.
- Math: serve the site (`python -m http.server 8765 --bind 127.0.0.1 --directory build/site`),
  open each page with math in a browser and run `tools/check_math_rendering.js` (MathJax
  errors, TeX left as text, empty formulas); then look at a screenshot. Without a browser tool
  in the cloud, `pip install playwright && playwright install chromium` and drive it from a
  short script.
- Mermaid: MkDocs Material's own integration renders diagrams in a closed shadow root, so a
  script cannot measure the labels: screenshot each of the 8 diagrams, light and dark scheme,
  and look. Do not add a second Mermaid loader (that was the bug).
- `[[` in code is protected from the wiki-link plugin by `tools/mkdocs/code_brackets.py`;
  nested lists may be written normally inside code.
- Before every commit: the doc test, the style check, the strict build, ruff on changed Python.
  After a docstring change, also the engine suite: `PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider -m "not timed"`.

## 7. Known facts the docs must state correctly

- Importing NumPy before PyCauset slows PyCauset's BLAS calls (NumPy's OpenBLAS threads spin):
  documented in the Performance Guide, not in introductions. It is an R2 must-fix (R2.md 1e).
- Some results lose their structure (`S.dot(S)` of a SymmetricMatrix, `cholesky` factors ...):
  NEXT.md 3b lists them; document as the code behaves.
- The top-k eigen API: `eigh` / `eig` / `eigvalsh` / `eigvals` give the whole spectrum without
  `k` and the k largest with it; the specific solvers (`eigvals_arnoldi`, `eigvals_skew`,
  `eig_skew`) stay callable (maintainer's decision).
- `pc.max`, `pc.min` and `pc.sum` are in `pycauset.__all__`.
