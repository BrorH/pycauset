# Docs dogfooding: the log

One entry per round of [Docs Dogfooding](../project/protocols/Docs%20Dogfooding.md): a fresh agent
builds one new thing from the documentation alone and logs every guess. The PR fixes the
documentation and adds the entry here.

**Next due:** before Release 2. Kind: **a dtype** (rotation step 3), for example bfloat16.

| Date | Kind | Built | PR | Gaps | Themes |
|---|---|---|---|---|---|
| 2026-12-21 | audit (plans only, nine additions) | three agents planned logaddexp, nanvar, lstsq past the memory, fancy indexing, cumsum, bfloat16, a banded structure, a de Sitter space with a question, a NumPy export helper; nothing built | [#320](https://github.com/BrorH/pycauset/pull/320) | about 40 statements, 11 open items | the memory and disk system was absent from the protocol; the atlas and the read gate were not in CI; stale names. Record: `design/ADDING_THINGS_AUDIT.md` |
| 2026-12-21 | a new family (rotation step 2) | cumsum, cumprod, nancumsum, nancumprod: the scan family | [#332](https://github.com/BrorH/pycauset/pull/332) | 15 | write order and result sinks past the memory (`map::OutRows`, catalog 595); rules that lived only in code (checked integer arithmetic, the accumulation dtype in Python); atlas references for step-rounded results; the timing and speed gates for a new operation; build behind a proxy; the facade's line limit |
