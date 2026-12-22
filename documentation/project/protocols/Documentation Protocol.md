# Documentation Protocol

This protocol exists so documentation stays **hard to miss**, **hard to rot**, and **easy to expand**.

The docs structure follows a Diátaxis-style intent split:

- **Guides**: workflows (how to accomplish a task).
- **API reference**: what the surface is and how to call it.
- **Internals**: how it works and where it lives.
- **Dev handbook**: contributor workflows and process.

It is written for humans first. Avoid "writer meta" (how the doc was produced, constraints that only mattered during drafting, etc.). Put the reader’s needs first.

---

## 1) The rule: every change must have a doc footprint

If you change behavior, add a feature, or add a new type/op, you must leave a doc footprint that answers:

- What changed?
- Who is it for (user vs contributor)?
- How do I use it?
- What are the constraints and failure modes?

### Doc impact assessment (required)

Before you touch docs, classify the change:

- **API change** (new/changed public function/class/parameter)
- **Behavior change** (same API but different semantics)
- **Performance change** (new fast-path, new routing, new thresholds)
- **Internals change** (new storage format, new kernel path, new invariants)

Then apply the mapping below.

---

## 2) Where to document (mapping)

### A) Source code headers (file level)

A source file (`.hpp`, `.cpp`, `.py`) whose role is not plain from its name starts with a
comment that answers (most files have one; no check enforces it):
- **What** this file contains (classes, functions, modules).
- **Why** it exists (architectural role).
- **Key dependencies** or interactions (e.g., "Implements the LAPACK kernels of CpuSolver").
- **Thread-safety** or **Performance** notes if relevant.

This is for the *maintainer* reading the code, not the user.

### B) API reference (`documentation/docs/`), mandatory for user-facing surfaces

Add/update:

- `docs/classes/` if you add/modify a class (hand-written; a test checks that each page
  names every public member).
- `docs/functions/` if you add/modify a public function. These pages are **generated from the
  docstrings**: edit the docstring in `python/pycauset/`, then run
  `PYTHONPATH=python python tools/gen_api_docs.py`; never edit the page
  (`tests/engine/test_api_docs.py` fails when a page is not the generator's output).
- `docs/parameters/` if you add a new config parameter or global knob.

Minimum expectation for API reference pages:

- Signature + parameters
- Return type(s)
- Exceptions / warnings
- At least one example that actually runs

### C) Guides (`documentation/guides/`), mandatory for “how do I use this?”

Guides are where we teach workflows.

Rules:

- Prefer **modifying an existing guide** over adding a new one.
- Add a new guide only if it represents a new domain.

Minimum expectation for guides:

- A problem statement (“what you’re trying to do”)
- A minimal example
- One realistic example (with caveats)
- Links to the relevant API reference pages

### D) Internals (`documentation/internals/`), mandatory for architecture/backend changes

Internals are for contributors and future maintainers.

Minimum expectation for internals:

- Data model / invariants
- Where in the codebase the behavior lives
- How to extend it safely
- Common failure modes and debugging tips

### E) Developer pages, mandatory for process / contributor UX

Two places, by reader: the site's "Developers" section (`documentation/project/` and
`documentation/internals/`: how the code works and how to change it, for anyone) and the
repository's developer records (`documentation/dev/`, not on the site: plans, the bug log,
design records, the atlas; `documentation/dev/README.md`). A rule a contributor must follow
goes on a site page (a protocol, an internals page); a design record may explain it but is not
where it is first stated.

Use dev handbook pages when:

- onboarding needs to change,
- build/test workflows change,
- “how to do work safely” changes.

---

## 3) Linking protocol (MkDocs roamlinks)

MkDocs supports wiki links, and we use them deliberately.

### Use explicit links (preferred)

Prefer explicit, stable links that include the path, so the target is unambiguous:

- `[ [docs/functions/pycauset.matmul.md|pycauset.matmul] ]`
- `[ [docs/functions/pycauset.matrix.md|pycauset.matrix] ]`
- `[ [internals/DType System|internals/DType System] ]`

Note: `mkdocs-roamlinks-plugin` treats any `.` in the filename as “has an extension”, so for targets like `pycauset.matmul` / `pycauset.matrix` you should include the `.md` suffix.

### Avoid ambiguous links

Avoid short wiki-links like `Matrix`, `Installation`, etc. unless you are sure there is only one plausible target.

### Add “See also” sections

Most pages should end with a short “See also” list of 3–8 links. This is what makes the docs scale.

---

## 4) Quality bar (what “good docs” looks like)

### Reader-first openings

Start with what the reader wants to do, not properties of the document.

Good:

- “This guide shows how to store disk-backed matrices and control the storage directory.”

Bad:

- “This document is the canonical source of truth and is not time-based.”

### Staleness checks (required)

When editing a page, quickly verify:

- Does it mention files that no longer exist?
- Does it mention APIs that no longer exist?
- Does it promise performance behavior that isn’t enforced?

If you can’t verify something easily, rewrite it to be:

- specific but testable (“runs through the engine entry function”), or
- scoped (“GPU support is available for selected operations; see …”), or
- explicitly marked as a plan (link to a plan doc).

### Write for the reader, not from the writer's week (Grice's maxims)

A page is read by someone who was not there while it was written. Before a sentence goes in, ask
whether this reader, on this page, at this point, needs it. Four failures to look for:

- **Relevance.** Nothing goes in because the writer just worked on it (a fix of last week, an
  install detail, a stop button). A caveat belongs on the page about that topic, not in the
  first paragraphs of an introduction.
- **Quantity.** Say one thing well and leave room. An introduction tells a story and shows what
  the library is for; it does not prove itself with numbers, feature lists or class names.
  Measurements live in BENCHMARKS.md and the Performance Guide, release contents in
  CHANGELOG.md.
- **Manner.** Use the form the reader expects: dependencies as a list on the Installation page;
  results as an interactive session (```pycon, `>>>` lines followed by what Python prints:
  the doc test checks the output), not `print(...)  # value`; `A.dot(B)` for a product (`@` is
  the same operation, said once); print the object (its repr names its class), never
  `type(x).__name__`.
- **Public, not private.** The site is read by users. No working notes: who decided what and
  when ("maintainer, 2026-12-05"), review records (`documentation/dev/`, bug catalog rows, sessions), release
  codenames (R1, R2). State the behaviour; the history is in git.
- **Durability.** No "this release", "now", "currently", "new", "recently": they are false in
  four months. A statement that holds for some versions names them ("from 0.8 on").

Examples show a task a user does and the answer they care about, with the simplest setup that
makes the point: a small literal matrix, `pc.ones`, a sprinkled causal set. No set-up machinery
(random generators, helper functions, NumPy plumbing) unless it is what the example is about;
a function a reader has not met yet is introduced in the prose first, with a link to its page.
Every function, method or class named in running text links to its API page.

### Avoid hyper-local details

Avoid including details that were only true during a single development session (temporary constraints, incidental path names, one-off benchmark numbers) unless they are truly stable.

---

## 5) Definition-of-done checklist (docs)

Before marking a task complete:

1. [ ] API reference updated (if public)
2. [ ] Guide updated (if user-facing)
3. [ ] Internals updated (if backend/architecture)
4. [ ] Cross-links added (minimum: 3 relevant links)
5. [ ] Examples are correct and match the current API
6. [ ] No “writer meta” at the top of the page
7. [ ] A new page is in `mkdocs.yml`'s `nav` (`mkdocs build --strict` fails on a page missing from
       it; function pages are reached from `docs/functions/index.md`)
8. [ ] `python tools/check_docs_style.py PAGE ...` reports nothing new on the pages changed (the
       mechanical part of §4)

---

## 6) Templates (copy/paste)

### Template: new API reference page

- What it is
- Signature
- Parameters
- Returns
- Exceptions/warnings
- Examples
- See also

### Template: new guide section

- Goal
- Minimal example
- Practical example
- Pitfalls
- See also

---

## See also

- `documentation/project/protocols/NumPy Alignment Protocol.md`
