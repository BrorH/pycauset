# Handover: a night of improving the PyCauset documentation

You are a cloud session with one job: make the PyCauset documentation good for a reader who has
never seen it, by iterating all night with subagents that critique, score and rewrite. Work
slowly and steadily. Do not touch the engine, the tests' logic or the review records; nothing
but the documentation (and docstrings, for the API pages) changes tonight.

Read this page whole, then `documentation/project/protocols/Documentation Protocol.md`
section 4 (the rules). `CLAUDE.md` has the build and the repo's rules.

## 1. The goal, in the maintainer's words

"Spend a lot of time on this. We definitely don't need more docs: the amount is fine, but keep
iterating." Make sure everything is correct, every user-facing function has its page with
examples and See also links, the guides tell a story, and nothing reads as written by an AI
agent. No new pages.

## 2. What the maintainer rejected (the whole night is about not repeating it)

They read the first rewrite and were "hugely disappointed": three pages in, glaring issues, "AI
slop", "embarrassing". The common root, which they asked to be eliminated, not patched: **the
pages were written from the writer's context, not the reader's** (Grice's maxims). Every
complaint, with what it is an instance of:

1. **Rhetoric.** "Its physics is linear algebra on the causal matrix", "built so those matrices
   do fit": "the most AI written stuff ever". Plain statements of what the library is and does.
2. **False claims about what matters.** "The sets worth studying have hundreds of thousands to
   millions of elements": untrue, small and larger sets are interesting. Never say which physics
   is worth doing.
3. **Examples that show internals.** A first example printing `type(C).__name__` and the
   Myrheim-Meyer dimension: "who the hell wants to print type(C).__name__ as their first
   calculation?" A newcomer does not know what "TriangularMatrix bool" means. Show a task and
   the answer the user wants.
4. **Recency bias (relevance).** "Stops on Ctrl-C" on the front page: true, but a hyper-specific
   reference to what the developers had just worked on. Likewise "Plotly is installed too" in
   passing, the import-order caveat in the Quickstart's opening. A caveat lives on the page about
   its topic.
5. **Proving instead of telling (quantity).** The front page "tries so hard to prove itself"
   that there is "no room to breathe, no story". Release contents on the front page: they
   belong in CHANGELOG.md.
6. **The wrong form (manner).** Dependencies in passing instead of a list. `print(x)  # value`
   instead of an interactive Python session. `@` everywhere: "I never use @, I use .dot(), and a
   lot of other people do too; don't make people think it's a special operation."
7. **Claims that rot (durability).** "Not supported in this release": what does that mean in
   four months? No "this release", "now", "currently", "new".
8. **Complicated setups.** Snippets opening with `rng = np.random.default_rng(0);
   A = pc.asarray(rng.standard_normal((1000, 1000)))`: don't introduce new concepts in the
   setup. Use a small literal, `pc.ones`, `pc.diag`, a sprinkled set.
9. **Unlinked names.** Every function named in prose (e.g. `pc.set_export_max_bytes(n)`) links
   to its API page.
10. **Internal notes on the site.** "Experimental in Release 1 (maintainer, 2026-12-05) ...
    review/VERIFY.md (entry 52)": "I don't want to be referenced as maintainer." Guides: no
    names, decision dates, record numbers, `review/` paths or R1 / R2 codenames. (Internals pages
    may point at design files in the repo.)
11. **Math must render, always.** `\text{ if }` came out as "1i", "otherwise" as "ois".
12. **Mermaid must render, always.** Labels misaligned or outside their boxes.
13. **Monospace grids must line up** (the bool "blocks" display in Visualization).
14. **Show what you describe.** Visualization's "Figures for a paper" has no figure.

The earlier session's own mistakes, so you avoid them: its writer brief told agents to "show
shapes, dtypes, class names" (they did); its checkers verified facts, never whether a sentence
was worth reading; it did not read its own output before calling it done; it left the internals
and API pages out of scope; it assumed rendering instead of looking at it.

## 3. Where things stand

- **The standard to match**, rewritten by hand: `documentation/index.md`, `README.md`,
  `documentation/guides/Installation.md`, `documentation/guides/Quickstart.md`.
- **The other guides and the 15 how-to recipes** have had one rewrite, critique and fix round
  against `review/docs/WRITER_BRIEF.md`. Better, not good. `python tools/check_docs_style.py`
  reports about 90 hits in `guides/` (mostly print-and-comment examples, unlinked names, some
  `@` and class-name prints) and about 400 on pages no round has touched: the API reference
  (`docs/functions/` generated from docstrings, `docs/classes/`, `docs/index.md`) and the
  developer pages.
- `guides/Structured Operation Tables.md` was created against "no new pages" (the Matrix
  Guide's result tables, moved off it): fold the tables back into the Matrix Guide in a short
  form, or keep the page only if the judges show it helps; then remove it from `mkdocs.yml`.
- Rendering is fixed (MathJax SVG pinned to 3.2.2; Mermaid through MkDocs Material's own
  integration only, never a second loader; code in system monospace fonts; `[[` in code
  protected by `tools/mkdocs/code_brackets.py`), checked on sample pages only.

## 4. Setup (once)

1. Build the engine (Linux): `pip install scipy-openblas64==0.3.34.481.3`, then
   `cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release` and `tools/build.sh`. Install the docs
   tools: `pip install -r requirements-docs.txt` (and `pip install ruff`).
2. A browser for rendering checks: `pip install playwright && playwright install --with-deps
   chromium`.
3. Check the baseline passes (section 7), and keep the scoreboard
   `review/docs/SCORES.md`: one table per round (page, section, score, judge's main complaint),
   newest round on top, so the maintainer sees the trajectory in the morning.

## 5. The night: rounds

Each round is one pass of judge, rewrite and re-judge over a set of pages, followed by your own
review and a commit. Run rounds until the stopping rule (section 6). A round:

1. **Pick the pages** (batches of 3-4 related pages). Round 1: every guide, every how-to,
   README and the home page. Later rounds: the pages with the lowest scores so far, plus a
   rotating sample of the rest (good pages drift when neighbours change). From round 3 on, also
   the API reference: `docs/index.md`, `docs/classes/`, then the function pages through their
   docstrings (section 8).
2. **Judge** with `review/docs/judge_workflow.js` (it needs Ultracode on or the maintainer's
   "use a workflow"; copy it to your scratchpad and give `scriptPath`):
   `args: {batches: [[...], ...], threshold: 7, persona: ...}` (threshold 7 in the first rounds,
   8 once nothing scores below 7). Each judge reads its pages
   whole and grades every section 1-10 with quotes; sections below the threshold go to a
   writer with the judges' exact quotes; fresh judges grade the rewritten pages.
3. **Rotate the persona.** Default (omit `persona`): knows Python and NumPy, never heard of
   causal sets or PyCauset. Every third round use one of: a physics PhD student who knows causal
   set theory but not PyCauset, and wants to get a sprinkle and its Pauli-Jordan spectrum
   working; a NumPy power user evaluating whether PyCauset can replace NumPy for big
   structured matrices; an impatient reader who gives each page 30 seconds. Write the persona as
   a paragraph like the default one in the script.
4. **Read the result yourself.** Read every page the round changed, top to bottom, in the
   rendered site, not the diff. The agents check each other; only you can see whether it reads
   as one voice and one story. Fix by hand what you can fix quickly. Reject a rewrite that is
   worse (git checkout the page) and say so in the scoreboard.
5. **Mechanical and rendering checks** (section 7); fix what fails.
6. **Record** the round's scores in `review/docs/SCORES.md`.
7. **Commit** the round (message: the round number, the pages, the score change), `git fetch`,
   fast-forward push to `main`, and look at CI when it finishes (about 16 minutes).

Without a workflow, do the same loop by hand with the Agent tool: a judge agent (the persona
and grading instructions from `judge_workflow.js`, structured grades, no edits), then a writer
agent per low page with the exact quotes, then a fresh judge.

Rules for the agents, every round: writers and judges are always different agents; a judge
never edits; a writer gets `review/docs/WRITER_BRIEF.md`, Documentation Protocol section 4 and
the judges' quotes; two writers never edit the same file at once; nobody creates a page.

## 6. When to stop

Stop when two consecutive rounds over the whole set (guides, how-tos, README, home, API index
and class pages) leave no section below 8 and change nothing a judge flags as wrong, and the
checks of section 7 are clean everywhere. If that has not happened by morning, stop at a round
boundary with everything committed. Either way, finish with a short summary at the top of
`review/docs/SCORES.md`: what improved, what still scores lowest, and what you would do next.

## 7. Checks (every round, before the commit)

- Examples: `PYTHONPATH=python PLOTLY_RENDERER=json MPLBACKEND=Agg python -m pytest -q -p no:cacheprovider tests/engine/test_doc_snippets.py`.
  It runs every ```python block and every ```pycon session (as doctests: the shown output is
  checked against the real one) of the guides, how-tos, home page, README and API pages.
- Style: `python tools/check_docs_style.py` (print-and-comment, class-name prints, `@` in
  examples, dashes, stale words, unlinked names, internal references). Drive it to zero on the
  pages the round touched; it is a floor, not the bar.
- Site: `NO_MKDOCS_2_WARNING=1 mkdocs build --strict -d build/site` (never `-q`).
- API pages, after a docstring change: `PYTHONPATH=python python tools/gen_api_docs.py`, then
  `--check`, then `tools/gen_stub.py --check`, ruff on the changed Python, and the engine suite
  `PYTHONPATH=python python -m pytest tests/engine -q -p no:cacheprovider -m "not timed"`.
- Rendering, on every page the round touched that has math, a diagram or a monospace grid:
  serve `build/site` (`python -m http.server 8765 --bind 127.0.0.1 --directory build/site`),
  open the page with Playwright, run `tools/check_math_rendering.js` (MathJax errors, TeX left
  as text, empty formulas), and screenshot the formulas, each Mermaid diagram (in the light and
  the dark scheme) and each grid; look at the screenshots. Mermaid renders in a closed shadow
  root, so only a screenshot shows a label outside its box. 11 pages have math, 8 have Mermaid.

## 8. The API reference

The function pages in `documentation/docs/functions/` are generated from docstrings in
`python/pycauset/_internal/api/*.py` (and a few elsewhere) by `tools/gen_api_docs.py`: edit the
docstring, never the page. Their Examples follow the same rules as the guides (a short session
with real output, the simplest setup, `.dot()`), and every See Also names the function's natural
neighbours. Class pages (`docs/classes/`) and `docs/index.md` are hand-written. Judge these with
a persona looking something up: "I know what I want to do; does this page tell me how, fast?"

## 9. Facts the docs must state correctly

- Importing NumPy before PyCauset slows PyCauset's BLAS calls (NumPy's OpenBLAS threads spin):
  it belongs in the Performance Guide, not in introductions.
- Some results lose their structure (`S.dot(S)` of a SymmetricMatrix, the `cholesky` factor,
  ...): `review/NEXT.md` 3b lists them. Document them as the code behaves.
- Eigenproblems: `eigh` / `eig` / `eigvalsh` / `eigvals` give the whole spectrum without `k` and
  the k largest with it; the specific solvers (`eigvals_arnoldi`, `eigvals_skew`, `eig_skew`)
  stay callable.
- `pc.max`, `pc.min` and `pc.sum` are in `pycauset.__all__`.
- When the code and a page disagree, the code wins; when the code looks wrong, write it in
  `review/docs/SCORES.md` under "for the maintainer", do not document a bug as intended.
