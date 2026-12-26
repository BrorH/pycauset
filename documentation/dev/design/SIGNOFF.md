# Bror's sign-off: exceptions to the shared layers

**If you are Bror and a PR shows a yellow "Bror's sign-off": this needs you personally.** No
agent, thread or coordinator may clear it, even though they act under your GitHub account.

## Why it exists

The shared layers (the plan, the reader, the writer, the working memory: LAYER_ENFORCEMENT.md)
decide memory and disk in one place. In December 2026 nearly every memory or disk fault came from a
routine that decided these things itself: reads repeated many times over, gigabytes of scratch no
plan knew about, results written twice (`analysis/memory-faults-history/VERDICT.md`). The rules
therefore lock the layers. Code that goes around them does not compile, or fails a check.

Sometimes a routine really does need its own route. That is allowed, but only as a **declared
exception**. And an exception must not become the easy way out for every new operation an agent
writes. Agents do most of the programming here, and on their own they drift towards the special
case. So every exception waits for a human decision, and that human is Bror.

## How it works

| what a PR does | its checks |
|---|---|
| uses the layers | green |
| goes around a layer **without declaring it** | red: it does not compile (a key), or "R2 rules" / "Layer guards" fail |
| goes around a layer **as a declared exception** | **yellow**: "Bror's sign-off" stays pending, and the PR cannot merge |
| the same, after Bror signs off in a review at its head commit | green |

A declared exception is one of: a file added to a key's legacy list (`core/Legacy*Grants.inc`), a
bypass count of `tools/layers.json` that rises (a ratchet such as `bypass_ratchet.json` or `memory_ratchet.json`, a meter's
`KNOWN` list, the operator table's read classes and exemptions) or is taken out, a new shared layer with
an open lock, a lock opened or removed, or a layer declared to need no block. `tools/check_pr_rules.py --only signoff` lists them. A PR that leaves
such a list alone, or only takes entries out, needs nothing from Bror: the list's existing entries
asked for him once, on the PR that added them. A new entry asks even when another goes out in the same
PR (the list's size unchanged: `check_layers.entries`).

**Yellow on GitHub.** A required check has no yellow of its own. So the sign-off is a commit
status (context `Bror's sign-off`) that `.github/workflows/bror-signoff.yml` sets on every push. It
is `success` with no exception, and `pending` (GitHub's yellow dot) while an exception waits.
A required status that is pending blocks the merge just as a red one does. The report is empty, byte for byte, when there is no exception, and the workflow treats a blank report as none; `tests/engine/test_signoff.py` holds both ends (a stray newline once turned every PR yellow). When an exception is taken out again, the next run turns green and deletes the comment. The workflow also posts
one comment on the PR, written for someone who has forgotten all of this, which says what the
exception is and what to do.

**The sign-off.** Bror submits a review on GitHub ("Files changed", then "Review changes") that
contains the sentence `I sign off on these exceptions`. It may be an approval or a comment: the
agents open their PRs under his account, and GitHub does not let a PR's author approve it.
It counts only for the commit it was given on, and a new push asks again. A later review of his that
requests changes, or the review's dismissal, takes it back (`check_pr_rules.signed_off`, tested in
`tests/engine/test_signoff.py`).

## What it cannot do

Agents act under Bror's GitHub identity, so GitHub cannot tell his review from theirs. What holds
this is the rule, written here, in CLAUDE.md and in the PR comment, plus the review being visible
on the PR. The way to make it hold on GitHub itself is for the agents to act under an identity of
their own (a bot account or a GitHub App). A required review from BrorH would then be his alone.

The status is required on r2 only once it is in r2's ruleset ("r2 required checks": add the context
`Bror's sign-off`).
Only the commit status carries that name. The workflow's job is called `sign-off status`, because
a required check is also met by a check run of the same name, and the job's run succeeds whenever
it finishes, yellow or not. A workflow's own PR (`tools/bot_pr.sh`: the bug catalog, the benchmark
runs) starts this workflow by hand, as it does the other two required checks, and merges only once
the status is green.
