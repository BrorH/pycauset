# Second documentation pass: write for the reader

Repo C:/Users/ireal/Documents/Projects/pycauset. The maintainer read the first rewrite and found the
same failure on every page: it was written from the writer's context, not the reader's. Your job
is to fix that on your pages. The facts on the pages were checked against the code last round;
keep them correct, but change what is said, where, and how.

## Read first
- documentation/project/protocols/Documentation Protocol.md, section 4, especially "Write for the
  reader, not from the writer's week (Grice's maxims)": it is the rule.
- The reference for voice and examples: documentation/guides/Quickstart.md and
  documentation/index.md (rewritten by hand to this standard). Match them.

## What the maintainer rejected (do not repeat any of it)
- **Recency.** Details salient to the developers, not to this reader here: "stops on Ctrl-C" in
  an introduction, "Plotly is installed too" in passing, the import-order caveat in an opening,
  fixes, VERIFY rows, sessions. A caveat lives on the page about its topic.
- **Proving instead of telling.** Feature lists, benchmark numbers, class names and dtypes
  printed to show off (`print(type(C).__name__, C.dtype)`), release contents. Introductions tell
  what a thing is for and show it used, with room to breathe. Numbers belong where the reader
  is choosing or tuning (Performance Guide, a scaling section), and come from BENCHMARKS.md.
- **The wrong form.** `print(x)  # value` comments: use an interactive session instead,
  ```pycon blocks with `>>>` lines followed by exactly what Python prints (the doc test checks it;
  `...` in an output line matches anything, so use it for long floats or timings). Use
  `A.dot(B)` for products; say once per page, where it first matters, that `A @ B` is the same.
  Dependencies, options and settings as lists or tables, not in passing.
- **Durability.** No "this release", "now", "currently", "new", "recently", "at the moment".
- **Complicated setups.** No `rng = np.random.default_rng(0); A = pc.asarray(rng.standard_normal(...))`
  openings. Use the simplest data that makes the point: a small literal matrix
  (`pc.matrix([ [4.0, 1.0], [2.0, 3.0] ])`), `pc.ones`, `pc.identity`, `pc.diag`, a sprinkled
  causal set. Only use random data when the point needs it, and then once, plainly.
- **Rhetoric.** "Its physics is linear algebra on...", "built so those matrices do fit", claims
  about which sets or which physics are worth studying (sets of every size matter). No em or en
  dashes, no emojis, no marketing words.
- **Unlinked names.** Every PyCauset function, method or class named in running prose links to
  its API page with a relative Markdown link and code formatting, e.g. from a page in
  documentation/guides/: [`pc.solve`](../docs/functions/pycauset.solve.md); from
  documentation/guides/howto/: [`pc.solve`](../../docs/functions/pycauset.solve.md); classes:
  ../docs/classes/matrix/pycauset.SymmetricMatrix.md etc. Check each target exists (ls). Inside
  code blocks nothing is linked. Link a name once per section, not every mention.

## Mechanics
- The doc test runs every ```python and ```pycon block of a page in order, in one namespace,
  from the first block that imports something. Each page must start its code with an import.
  Keep pages fast (whole page under ~3 s), deterministic (seed=), files only in a temporary
  directory (`tempfile.mkdtemp()` in a ```python block is fine), no `.show()`.
- Nested lists in code: write `[ [1, 2], [3, 4] ]` with spaces (the link plugin rewrites `[[`).
- Run your pages' test after every page:
  `PYTHONPATH=python PLOTLY_RENDERER=json MPLBACKEND=Agg python -m pytest -q -p no:cacheprovider tests/engine/test_doc_snippets.py -k "<file stem>"`
  (for how-to pages use a distinctive part of the file name).
- Keep the existing figures where they help; don't create new ones unless a page clearly needs
  one. Keep [[...]] wiki links to other guides as they are.
- This is the maintainer's everyday PC: small runs only, no windows, no builds, no git add/commit.
