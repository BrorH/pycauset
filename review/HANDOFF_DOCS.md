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
3. `review/docs/judge_workflow.js` and `rewrite_workflow.js` are from the earlier, expensive
   session: do not run them tonight.
4. Check the baseline passes (section 7), and keep the scoreboard
   `review/docs/SCORES.md`: one table per round (page, section, score, judge's main complaint),
   newest round on top, so the maintainer sees the trajectory in the morning.

## 5. The night: rounds, on a small budget

**Budget (hard).** At most **3 subagents per round** and **30 in the whole night**. Count them in
`review/docs/SCORES.md`. No Workflow tool, no fan-outs: single subagents only (the Agent tool,
one call each), on a cheaper model than yours where your tools allow choosing it.

**Who does what.** You write. Subagents only judge. The point of a judge is a mind that is
independent of yours, so your habits do not grade themselves:
- every judge is a **new** subagent (never continue an earlier one), given the persona, the
  pages to read and the grading instructions below, and nothing else: not your reasoning, not
  what you changed, not what the last judge said;
- a judge never edits files;
- you never grade your own work; a page you rewrote is scored only by a later, fresh judge.

**A round:**
1. **Pick 4-6 pages.** First the pages that score lowest or have not been judged yet (start
   with the guides; README and the home page early; the how-tos and the API index and class
   pages later). Every few rounds, include one page that scored well before, to catch drift.
2. **Judge** with 1-2 fresh subagents (3 pages or so each). The grading instructions, as the
   prompt: *"[persona]. Read these pages whole, in order, as that reader: [paths] (repo root:
   [path]; [[...]] are links, ```pycon blocks are Python sessions). Grade every section (each ##
   heading, and the opening before the first) from 1 to 10: 7 = fine, I'd keep reading; 9 = a
   pleasure. For every section below 9 quote the exact words that lost you and say why: jargon
   before it is explained, a setup more complicated than the point, internals instead of a result
   I care about, detail there for the developers, showing off, no 'why would I want this',
   walls of text, anything that seems wrong. Do not edit files. Reply as a table: page, section,
   score, quotes and reasons."*
3. **Rewrite yourself** every section below 8, working from the judges' exact quotes, against
   `review/docs/WRITER_BRIEF.md` and Documentation Protocol section 4. Run each example you
   touch. Read each changed page in the rendered site when you are done.
4. **Re-judge** the rewritten pages with one more fresh subagent (a different persona than the
   one that marked them down, if the budget allows; otherwise the same persona in a new agent).
   If it scores a section lower than before, revert that section.
5. **Checks** (section 7), the **scoreboard** (`review/docs/SCORES.md`: round, persona, page,
   section, score before and after, subagents used so far), **commit**, `git fetch`,
   fast-forward push to `main`, and look at CI when it finishes.

**Personas.** Default: knows Python and NumPy, has never heard of causal sets or PyCauset,
curious but impatient. Every third round one of: a physics PhD student who knows causal set
theory but not PyCauset and wants a sprinkle and its Pauli-Jordan spectrum working; a NumPy
power user deciding whether PyCauset can replace NumPy for big structured matrices; a reader who
gives each page 30 seconds. For the API pages: someone who knows what they want to do and wants
the page to tell them how, fast.

Work slowly. Between rounds, re-read the four reference pages (section 3) so your own voice
stays theirs.

## 6. When to stop

Stop when the 30 subagents are used, or when every page of the set (guides, how-tos, README,
home, API index and class pages) has been judged at least once since its last rewrite with no
section below 8 and the checks of section 7 are clean, or in the morning; always at a round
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
